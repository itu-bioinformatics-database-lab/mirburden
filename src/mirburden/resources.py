"""Readers for target maps, gene-set collections and gene weights, and the download of open resources.

Readers follow the formats distributed by miRTarBase, TarBase v9, TargetScan 8, MSigDB/Enrichr (GMT), gnomAD
(constraint metrics) and CRISPR screens (CRISPRbrain, DepMap), with the same filters as in the paper.
"""
from __future__ import annotations

import gzip
import io
import json
import os
import re
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .names import mkey, split_feature

# ---------------------------------------------------------------------------------------------- evidence rules
STRONG_EXP = re.compile(r"luciferase|reporter|western|qpcr|qrt-pcr|rt-pcr|elisa|immunoblot|northern", re.I)
TIER_RX = {"reporter": re.compile(r"reporter|luciferase", re.I),
           "western": re.compile(r"western|immunoblot", re.I),
           "qpcr": re.compile(r"qpcr|qrt-?pcr|rt-?pcr|northern", re.I),
           "clip": re.compile(r"clip|clash|chimer|par-?clip|degradome", re.I),
           "expression": re.compile(r"microarray|sequencing|seq\b|rna-?seq|ngs|proteom|psilac|mass spec|expression profil", re.I)}
NEURAL_RX = re.compile(r"neur|brain|cortex|cortical|hippocamp|cerebell|SH-?SY5Y|SK-?N-|neural|NPC|ipsc.*neur|"
                       r"astro|microgl|dopamin|motor neuron", re.I)
LOW_YIELD_RX = re.compile(r"reporter|luciferase|western|qpcr|qrt-?pcr|rt-?pcr|northern|elisa|immuno|in situ", re.I)
HIGH_YIELD_RX = re.compile(r"clip|clash|chimer|ago|hits|par-?clip|eclip|iclip", re.I)

# ---------------------------------------------------------------------------------------------- open sources
ENRICHR = "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName={}"
MSIGDB = "https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2024.1.Hs/{}.v2024.1.Hs.symbols.gmt"
TARGETSCAN = {"Summary_Counts.default_predictions.txt.zip":
              "https://www.targetscan.org/vert_80/vert_80_data_download/Summary_Counts.default_predictions.txt.zip",
              "miR_Family_Info.txt.zip": "https://www.targetscan.org/vert_80/vert_80_data_download/miR_Family_Info.txt.zip"}
GNOMAD = "https://storage.googleapis.com/gcp-public-data--gnomad/release/4.1/constraint/gnomad.v4.1.constraint_metrics.tsv"
# miRNA target libraries from MSigDB (C3 MIR): miRDB predictions, an open source that needs no account
MSIGDB_TARGETS = {"msigdb_mirdb.gmt": "c3.mir.mirdb"}
# first source that works is used (the paper's order); REACTOME and HALLMARK are optional extras
GENESET_SOURCES = {
    "GOBP": [("enrichr", "GO_Biological_Process_2025"), ("enrichr", "GO_Biological_Process_2023"), ("msigdb", "c5.go.bp")],
    "GOMF": [("enrichr", "GO_Molecular_Function_2025"), ("enrichr", "GO_Molecular_Function_2023"), ("msigdb", "c5.go.mf")],
    "GOCC": [("enrichr", "GO_Cellular_Component_2025"), ("enrichr", "GO_Cellular_Component_2023"), ("msigdb", "c5.go.cc")],
    "KEGG": [("enrichr", "KEGG_2026"), ("enrichr", "KEGG_2021_Human"), ("msigdb", "c2.cp.kegg_legacy")],
    "REACTOME": [("msigdb", "c2.cp.reactome"), ("enrichr", "Reactome_Pathways_2024"), ("enrichr", "Reactome_2022")],
    "HALLMARK": [("msigdb", "h.all"), ("enrichr", "MSigDB_Hallmark_2020")],
}
UA = {"User-Agent": "miRBurden (academic research software)"}


# ---------------------------------------------------------------------------------------------- helpers
def open_any(path):
    return gzip.open(path, "rb") if str(path).lower().endswith(".gz") else open(path, "rb")


def norm_col(c):
    return re.sub(r"[^a-z0-9]", "", str(c).lower())


def find_col(cols, exact=(), contains_all=(), exclude=()):
    nc = {c: norm_col(c) for c in cols}
    for e in exact:
        for c, n in nc.items():
            if n == norm_col(e):
                return c
    if contains_all:
        for c, n in nc.items():
            if all(k in n for k in contains_all) and not any(x in n for x in exclude):
                return c
    return None


def sniff(path):
    with open_any(path) as fh:
        head = fh.read(65536).decode("utf-8", "replace")
    first = head.splitlines()[0] if head else ""
    sep = "\t" if first.count("\t") >= first.count(",") else ","
    cols = [c.strip().strip('"').replace("\ufeff", "") for c in first.split(sep)]
    return sep, cols


def tidy_pairs(mir, gene, extra=None):
    d = pd.DataFrame({"mirna_raw": mir, "gene": pd.Series(gene).astype(str).str.strip().str.upper().values})
    if extra is not None:
        for k, v in extra.items():
            d[k] = v
    d = d[(d.gene != "") & (d.gene != "NAN") & d.mirna_raw.notna()]
    uniq = pd.unique(d.mirna_raw.astype(str))
    lut = dict(zip(uniq, [split_feature(n) for n in uniq]))
    d["mkey"] = d.mirna_raw.astype(str).map(lut)
    d = d.explode("mkey")
    d = d[d.mkey.notna() & (d.mkey != "")]
    return d.drop(columns="mirna_raw")


# ---------------------------------------------------------------------------------------------- target maps
def read_mirtarbase(path):
    """miRTarBase MTI table (csv, tsv or xlsx) -> mkey, gene, strong + one column per evidence type.
    Human miRNAs and human targets only; 'Non-Functional MTI' rows removed."""
    if str(path).lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(path, dtype=str)
        cols = list(df.columns)
    else:
        sep, cols = sniff(path)
        df = None
    cm = find_col(cols, exact=("miRNA", "mirna_name", "mature_mirna"), contains_all=("mirna",),
                  exclude=("species", "id", "family", "accession"))
    cg = find_col(cols, exact=("Target Gene", "target_gene", "target", "gene", "target_symbol", "gene_symbol"),
                  contains_all=("target", "gene"), exclude=("entrez", "species", "id"))
    csm = find_col(cols, contains_all=("species", "mirna"))
    cst = find_col(cols, contains_all=("species", "target"))
    csup = find_col(cols, contains_all=("support",))
    cexp = find_col(cols, contains_all=("experiment",)) or find_col(cols, contains_all=("method",), exclude=("id",))
    if cm is None or cg is None:
        raise ValueError(f"{path}: miRNA / target columns not recognised in {cols[:15]}")
    use = [c for c in (cm, cg, csm, cst, csup, cexp) if c]
    if df is None:
        df = pd.read_csv(path, sep=sep, usecols=use, dtype=str, low_memory=False, encoding_errors="replace")
    keep = pd.Series(True, index=df.index)
    keep &= (df[csm].astype(str).str.contains("sapiens|hsa|human", case=False, na=False) if csm
             else df[cm].astype(str).str.lower().str.startswith("hsa"))
    if cst:
        keep &= df[cst].astype(str).str.contains("sapiens|hsa|human", case=False, na=False)
    df = df[keep]
    sup = df[csup].astype(str) if csup else pd.Series("", index=df.index)
    exp = df[cexp].astype(str) if cexp else pd.Series("", index=df.index)
    nonfun = sup.str.contains("non-functional", case=False, na=False)
    df, sup, exp = df[~nonfun], sup[~nonfun], exp[~nonfun]
    strong = exp.str.contains(STRONG_EXP, na=False)
    if csup:
        strong |= sup.str.contains("functional mti", case=False, na=False) & ~sup.str.contains("weak", case=False, na=False)
    extra = {"strong": strong.values}
    for t, rx in TIER_RX.items():
        extra[t] = exp.str.contains(rx, na=False).values
    d = tidy_pairs(df[cm].values, df[cg].values, extra)
    return d.groupby(["mkey", "gene"], as_index=False).agg({c: "max" for c in ["strong"] + list(TIER_RX)})


def read_tarbase(path):
    """TarBase v9 table -> mkey, gene, low (low-throughput methods), high (CLIP-type), neural (neural context)."""
    sep, cols = sniff(path)
    cm = find_col(cols, exact=("mirna_name", "miRNA", "mirna"), contains_all=("mirna", "name"))
    cg = find_col(cols, exact=("gene_name", "gene_symbol", "geneName", "gene"), contains_all=("gene", "name"))
    csp = find_col(cols, exact=("species",), contains_all=("species",))
    cmeth = find_col(cols, exact=("experimental_method", "method"), contains_all=("method",))
    ctx = [c for c in cols if re.search(r"tissue|cell_type|cell_line|celltype|cellline|cell type|cell line", c, re.I)]
    cconf = find_col(cols, exact=("confidence",))
    if cm is None or cg is None:
        raise ValueError(f"{path}: TarBase columns not recognised: {cols[:25]}")
    use = [c for c in dict.fromkeys([cm, cg, csp, cmeth, cconf] + ctx) if c]
    chunks = []
    for ch in pd.read_csv(path, sep=sep, usecols=use, dtype=str, chunksize=2_000_000, low_memory=False, encoding_errors="replace"):
        ch = (ch[ch[csp].astype(str).str.contains("sapiens|hsa|human|9606", case=False, na=False)] if csp
              else ch[ch[cm].astype(str).str.lower().str.startswith("hsa")])
        if cconf:
            cf = pd.to_numeric(ch[cconf], errors="coerce")
            ch = ch[~(cf < 0.5).fillna(False)] if cf.notna().any() and cf.max() <= 1.0 else ch
        meth = ch[cmeth].astype(str) if cmeth else pd.Series("", index=ch.index)
        context = pd.Series("", index=ch.index)
        for cc in ctx:
            context = context + " " + ch[cc].fillna("").astype(str)
        extra = {"low": meth.str.contains(LOW_YIELD_RX, na=False).values, "high": meth.str.contains(HIGH_YIELD_RX, na=False).values,
                 "neural": context.str.contains(NEURAL_RX, na=False).values}
        chunks.append(tidy_pairs(ch[cm].values, ch[cg].fillna("").values, extra))
    d = pd.concat(chunks, ignore_index=True)
    return d.groupby(["mkey", "gene"], as_index=False).agg({"low": "max", "high": "max", "neural": "max"})


def _read_zip_table(path):
    if str(path).lower().endswith(".zip"):
        z = zipfile.ZipFile(path)
        name = [n for n in z.namelist() if not n.endswith("/")][0]
        return pd.read_csv(io.BytesIO(z.read(name)), sep="\t", dtype=str, low_memory=False)
    return pd.read_csv(path, sep="\t", dtype=str, low_memory=False)


def read_targetscan(summary_path, family_path=None):
    """TargetScan 8 Summary_Counts (+ miR_Family_Info) -> mkey, gene (human predictions with a negative cumulative
    weighted context++ score), as in the paper."""
    S = _read_zip_table(summary_path)
    cg = find_col(S.columns, exact=("Gene Symbol",))
    cf = find_col(S.columns, exact=("miRNA family", "miR family"))
    csp = find_col(S.columns, exact=("Species ID",))
    cw = find_col(S.columns, exact=("Cumulative weighted context++ score",), contains_all=("cumulative", "context"))
    crep = find_col(S.columns, exact=("Representative miRNA",))
    if csp:
        S = S[S[csp].astype(str) == "9606"]
    S = S.assign(w=pd.to_numeric(S[cw], errors="coerce"))
    S = S[S.w < 0]
    fam2keys = {}
    if family_path and os.path.exists(family_path):
        F = _read_zip_table(family_path)
        ff, fs, fm = find_col(F.columns, exact=("miR family",)), find_col(F.columns, exact=("Species ID",)), find_col(F.columns, exact=("MiRBase ID",))
        F = F[F[fs].astype(str) == "9606"]
        for fam, mid in zip(F[ff], F[fm]):
            fam2keys.setdefault(str(fam), set()).add(mkey(mid))
    rows = []
    if cf:
        g = S.groupby([cf, cg], as_index=False)["w"].min()
        for fam, sub in g.groupby(cf):
            keys = set(fam2keys.get(str(fam), set())) or {mkey("hsa-" + x if not str(x).lower().startswith(("mir", "let")) else x)
                                                          for x in str(fam).split("/")[:1]}
            for k in keys:
                rows.append(pd.DataFrame({"mkey": k, "gene": sub[cg].str.upper().values}))
    if crep:
        g = S.groupby([crep, cg], as_index=False)["w"].min()
        rows.append(pd.DataFrame({"mkey": g[crep].map(mkey).values, "gene": g[cg].str.upper().values}))
    return pd.concat(rows, ignore_index=True).drop_duplicates()


def read_pairs(path):
    """Any table with a miRNA column and a gene column (your own target map)."""
    sep, cols = sniff(path)
    cm = find_col(cols, exact=("mirna", "miRNA", "mirna_name", "mature_mirna"), contains_all=("mir",), exclude=("species", "id"))
    cg = find_col(cols, exact=("gene", "target", "target_gene", "gene_symbol", "symbol", "gene_name"), contains_all=("gene",),
                  exclude=("id", "entrez"))
    if cm is None or cg is None:
        raise ValueError(f"{path}: needs a miRNA column and a gene column; found {cols[:10]}")
    df = pd.read_csv(path, sep=sep, usecols=[cm, cg], dtype=str)
    return tidy_pairs(df[cm].values, df[cg].values)[["mkey", "gene"]].drop_duplicates()


def gmt_mirna_names(set_name):
    """miRNA names in a gene-set name of a miRNA target library: 'hsa-miR-21-5p' (Enrichr), 'MIR140_3P' (MSigDB
    miRDB), 'TGCACTG_MIR148A_MIR152_MIR148B' (MSigDB legacy: seed motif, then the miRNAs that share it)."""
    s = str(set_name).strip()
    if "_" not in s:
        return [s]
    toks = [t for t in s.split("_") if t]
    if toks and re.fullmatch(r"[ACGTU]{6,8}", toks[0], re.I) and len(toks) > 1:
        toks = toks[1:]
    names, cur = [], None
    for t in toks:
        if re.match(r"^(hsa-)?(mir|let|microrna)", t, re.I):
            if cur:
                names.append(cur)
            cur = t
        elif cur and re.fullmatch(r"[35]P|STAR|\*", t, re.I):
            cur = cur + "-" + t.lower()
        elif cur:
            cur = cur + "_" + t
    if cur:
        names.append(cur)
    return names or [s]


def read_target_gmt(path):
    """A miRNA target library as a GMT file: one line per miRNA, its target genes after the description."""
    mir, gene = [], []
    for name, genes in read_gmt(path).items():
        for m in gmt_mirna_names(name):
            mir += [m] * len(genes)
            gene += list(genes)
    if not mir:
        raise ValueError(f"{path}: no miRNA target sets found")
    return tidy_pairs(np.array(mir, dtype=object), gene)[["mkey", "gene"]].drop_duplicates()


def build_target_maps(rdir, evidence_maps=True):
    """All target maps found in rdir/targets -> {name: DataFrame(mkey, gene)}. Recognised: miRTarBase tables
    (file name contains 'mirtarbase' or 'MTI'), TarBase ('tarbase'), TargetScan Summary_Counts (+ miR_Family_Info),
    miRNA target libraries as GMT files (MSigDB C3 MIR, Enrichr miRTarBase or TargetScan libraries), and any other
    two-column table (map named after the file)."""
    tdir = os.path.join(rdir, "targets")
    files = sorted(f for f in os.listdir(tdir) if not f.startswith(".")) if os.path.isdir(tdir) else []
    maps, mtb, tb = {}, {}, None
    fam = next((os.path.join(tdir, f) for f in files if re.search(r"miR_Family_Info", f, re.I)), None)
    for f in files:
        p = os.path.join(tdir, f)
        lf = f.lower()
        if re.search(r"mir_family_info", lf):
            continue
        if re.search(r"mirtarbase|_mti|^mti|hsa_mti", lf):
            m = re.search(r"v(\d+)|(20\d\d)", f, re.I)
            lab = ("v" + m.group(1)) if m and m.group(1) else (m.group(2) if m else os.path.splitext(f)[0])
            mtb[lab] = read_mirtarbase(p)
        elif "tarbase" in lf:
            tb = read_tarbase(p)
        elif "summary_counts" in lf:
            maps["targetscan"] = read_targetscan(p, fam)
        elif lf.endswith(".gmt"):
            maps[re.sub(r"\.gmt$", "", f, flags=re.I)] = read_target_gmt(p)
        elif lf.endswith((".tsv", ".csv", ".txt", ".tsv.gz", ".csv.gz")):
            maps[re.sub(r"\.(tsv|csv|txt)(\.gz)?$", "", f, flags=re.I)] = read_pairs(p)
    if mtb:
        newest = max(mtb, key=lambda k: (len(mtb[k]), k))
        for lab, d in mtb.items():
            maps[f"mirtarbase_{lab}_all"] = d[["mkey", "gene"]]
            maps[f"mirtarbase_{lab}_strong"] = d[d.strong][["mkey", "gene"]]
        if evidence_maps:
            for t in TIER_RX:
                sub = mtb[newest][mtb[newest][t]][["mkey", "gene"]]
                if len(sub) > 500:
                    maps[f"mirtarbase_{t}_only"] = sub
    if tb is not None:
        maps["tarbase_all"] = tb[["mkey", "gene"]]
        for k in ("low", "high", "neural"):
            sub = tb[tb[k]][["mkey", "gene"]]
            if len(sub) > 500:
                maps[f"tarbase_{k}"] = sub
    if mtb and tb is not None:
        maps["consensus_mirtarbase_tarbase"] = mtb[newest][["mkey", "gene"]].merge(tb[["mkey", "gene"]], on=["mkey", "gene"])
    # identical maps are kept once
    seen, out = {}, {}
    for name, d in maps.items():
        if not len(d):
            continue
        h = hash("\n".join(sorted(d.mkey.astype(str) + "\t" + d.gene.astype(str))))
        if h in seen:
            continue
        seen[h] = name
        out[name] = d.drop_duplicates()
    return out


# ---------------------------------------------------------------------------------------------- gene sets
def read_gmt(path):
    out = {}
    with open(path, errors="replace") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 3 or not p[0].strip():
                continue
            genes = {re.sub(r",.*$", "", g).strip().upper() for g in p[2:]}
            genes.discard("")
            if genes:
                out[p[0].strip()] = genes
    return out


def build_collections(rdir, metabolic=("RECON3D", "HUMANGEM")):
    """Every rdir/genesets/<NAME>.gmt -> {NAME: [(set name, genes)]}; sets of 10-500 genes (8-500 for metabolic
    collections), identical sets kept once, as in the paper."""
    gdir = os.path.join(rdir, "genesets")
    out = {}
    if not os.path.isdir(gdir):
        return out
    for f in sorted(os.listdir(gdir)):
        if not f.lower().endswith(".gmt"):
            continue
        coll = re.sub(r"\.gmt$", "", f, flags=re.I).upper()
        lo = 8 if coll in metabolic else 10
        seen, rows = set(), []
        for name, genes in read_gmt(os.path.join(gdir, f)).items():
            g = frozenset(genes)
            if lo <= len(g) <= 500 and g not in seen:
                seen.add(g)
                rows.append((name, tuple(sorted(g))))
        if rows:
            out[coll] = rows
    return out


# ---------------------------------------------------------------------------------------------- gene weights
def read_loeuf(path):
    head = pd.read_csv(path, sep="\t", nrows=2)
    cl = find_col(head.columns, exact=("lof.oe_ci.upper", "oe_lof_upper", "lof_hc_lc.oe_ci.upper"),
                  contains_all=("lof", "oe", "upper"), exclude=("rank", "bin", "mis", "syn"))
    cg = find_col(head.columns, exact=("gene",))
    cmane, ccan = find_col(head.columns, exact=("mane_select",)), find_col(head.columns, exact=("canonical",))
    d = pd.read_csv(path, sep="\t", usecols=[c for c in (cg, cl, cmane, ccan) if c], dtype=str)
    d["loeuf"] = pd.to_numeric(d[cl], errors="coerce")
    d = d[np.isfinite(d.loeuf)]
    if cmane and (d[cmane].astype(str).str.lower() == "true").any():
        m = d[d[cmane].astype(str).str.lower() == "true"]
        rest = d[~d[cg].isin(m[cg])]
        if ccan:
            rest = rest[rest[ccan].astype(str).str.lower() == "true"]
        d = pd.concat([m, rest])
    return d.groupby(d[cg].str.upper())["loeuf"].min()


def read_screen(path):
    """A CRISPR screen table (gene, score/phenotype): -> weight = -score / sd, so that genes whose knock-down
    reduces survival count more (as in the paper). DepMap gene-effect matrices (models x 'SYMBOL (Entrez)') are
    averaged over models first."""
    head = pd.read_csv(path, nrows=2, sep=None, engine="python")
    genecols = [c for c in head.columns if re.match(r"^\S+ \(\d+\)$", str(c))]
    if genecols:
        d = pd.read_csv(path, usecols=genecols, dtype=np.float32)
        m = d.mean(axis=0, skipna=True)
        m.index = [re.sub(r" \(\d+\)$", "", c).upper() for c in m.index]
        s = m.groupby(level=0).mean()
    else:
        cg = find_col(head.columns, exact=("gene", "Gene", "gene_symbol", "symbol", "Gene Symbol"), contains_all=("gene",))
        cs = find_col(head.columns, exact=("score", "Phenotype", "phenotype", "gene_score", "lfc", "beta", "z"),
                      contains_all=("pheno",)) or find_col(head.columns, contains_all=("score",))
        if cg is None or cs is None:
            raise ValueError(f"{path}: needs a gene column and a score/phenotype column")
        d = pd.read_csv(path, usecols=[cg, cs], sep=None, engine="python")
        s = pd.to_numeric(d[cs], errors="coerce")
        s.index = d[cg].astype(str).str.upper()
        s = s.groupby(level=0).mean()
    s = -s.dropna()
    sd = s.std()
    if not np.isfinite(sd) or sd == 0:
        raise ValueError(f"{path}: scores have no spread")
    return s / sd


def read_weight_table(path):
    """Your own gene weight: a table with a gene column and one numeric column."""
    d = pd.read_csv(path, sep=None, engine="python")
    cg = find_col(d.columns, exact=("gene", "symbol", "gene_symbol", "gene_name"), contains_all=("gene",))
    num = [c for c in d.columns if c != cg and pd.api.types.is_numeric_dtype(d[c])]
    if cg is None or not num:
        raise ValueError(f"{path}: needs a gene column and a numeric weight column")
    s = pd.Series(d[num[0]].values, index=d[cg].astype(str).str.upper()).groupby(level=0).mean()
    return s


def build_weights(rdir, genes):
    """Gene weights on the gene universe: UNIFORM always; CONSTRAINT (1 - percentile rank of LOEUF) when a gnomAD
    constraint table is in rdir/weights; one weight per CRISPR screen in rdir/weights/screens; one weight per
    other table in rdir/weights (named after the file); PRIOR (number of lists containing the gene) from
    rdir/weights/prior/*.txt|*.gmt with at least 20 genes."""
    G = pd.Index(genes)
    w = {"UNIFORM": np.ones(len(G), np.float32)}
    wdir = os.path.join(rdir, "weights")
    if not os.path.isdir(wdir):
        return w
    for f in sorted(os.listdir(wdir)):
        p = os.path.join(wdir, f)
        if os.path.isdir(p) or f.startswith("."):
            continue
        if re.search(r"constraint", f, re.I):
            lo = read_loeuf(p)
            w["CONSTRAINT"] = (1 - lo.rank(pct=True)).reindex(G).fillna(0).values.astype(np.float32)
        elif f.lower().endswith((".tsv", ".csv", ".txt", ".tsv.gz", ".csv.gz")):
            name = re.sub(r"\.(tsv|csv|txt)(\.gz)?$", "", f, flags=re.I).upper()
            w[name] = read_weight_table(p).reindex(G).fillna(0).values.astype(np.float32)
    sdir = os.path.join(wdir, "screens")
    if os.path.isdir(sdir):
        for f in sorted(os.listdir(sdir)):
            if f.startswith("."):
                continue
            name = "CRISPR_" + re.sub(r"[^A-Za-z0-9]+", "_", re.sub(r"\.(tsv|csv|txt)(\.gz)?$", "", f, flags=re.I)).strip("_").upper()
            w[name] = read_screen(os.path.join(sdir, f)).reindex(G).fillna(0).values.astype(np.float32)
    pdir = os.path.join(wdir, "prior")
    if os.path.isdir(pdir):
        cnt = pd.Series(0.0, index=G)
        for f in sorted(os.listdir(pdir)):
            p = os.path.join(pdir, f)
            lists = read_gmt(p).values() if f.lower().endswith(".gmt") else [
                {x.strip().upper() for x in open(p) if x.strip()}]
            for g in lists:
                cnt[cnt.index.isin(list(g))] += 1
        if (cnt > 0).sum() >= 20:
            w["PRIOR"] = cnt.values.astype(np.float32)
    return w


# ---------------------------------------------------------------------------------------------- download
def _looks_like_web_page(path):
    with open(path, "rb") as fh:
        head = fh.read(2048).lstrip().lower()
    return head.startswith((b"<!doctype", b"<html", b"<?xml version")) or b"<html" in head[:512]


def _save(url, dest, log=print, limit=3e9, kind=None):
    """Download url to dest; returns True when a usable file is there. A site that answers with a web page (a bot
    check, a login or an error page) instead of the file is reported, and nothing is kept."""
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        log(f"  present: {os.path.basename(dest)}")
        return True
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=600) as r:
            size = int(r.headers.get("Content-Length") or 0)
            if size > limit:
                log(f"  {os.path.basename(dest)}: {size / 1e9:.1f} GB, above the limit; skipped")
                return False
            with open(part, "wb") as f:
                while True:
                    b = r.read(1 << 22)
                    if not b:
                        break
                    f.write(b)
        bad = None
        if os.path.getsize(part) == 0:
            bad = "the file is empty"
        elif _looks_like_web_page(part):
            bad = "the site answered with a web page instead of the file (often a bot check)"
        elif kind == "zip":
            with open(part, "rb") as fh:
                if fh.read(2) != b"PK":
                    bad = "the file is not a zip archive"
        elif kind == "gmt" and len(read_gmt(part)) < 10:
            bad = "the file holds fewer than 10 gene sets"
        if bad:
            os.remove(part)
            log(f"  could not download {os.path.basename(dest)}: {bad}. Open {url} in a browser and save the file as "
                f"{dest}")
            return False
        os.replace(part, dest)
        log(f"  downloaded {os.path.basename(dest)} ({os.path.getsize(dest) / 1e6:.1f} MB)")
        return True
    except Exception as e:  # noqa: BLE001
        if os.path.exists(part):
            os.remove(part)
        log(f"  could not download {url}: {e}")
        return False


def fetch_resources(rdir, collections=("GOBP", "GOMF", "GOCC", "KEGG"), targetscan=True, gnomad=True, log=print):
    """Download the openly available resources used by miRBurden into rdir:
    targets/ miRDB predictions (MSigDB C3 MIR) and TargetScan 8 predictions, genesets/ GO BP, GO MF, GO CC and KEGG
    (and REACTOME or HALLMARK if asked), weights/ gnomAD v4.1 constraint. miRTarBase, TarBase and CRISPR screens are
    added by you (see the README), because their sites require you to accept their terms or to choose the screen.
    Returns {resource: downloaded?}."""
    ok = {}
    log("target maps")
    for f, lib in MSIGDB_TARGETS.items():
        ok[f] = _save(MSIGDB.format(lib), os.path.join(rdir, "targets", f), log, kind="gmt")
    if targetscan:
        for f, url in TARGETSCAN.items():
            ok[f] = _save(url, os.path.join(rdir, "targets", f), log, kind="zip")
        if not ok.get("Summary_Counts.default_predictions.txt.zip") and os.path.exists(
                os.path.join(rdir, "targets", "miR_Family_Info.txt.zip")):
            os.remove(os.path.join(rdir, "targets", "miR_Family_Info.txt.zip"))
    log("gene-set collections")
    for coll in collections:
        coll = coll.upper()
        out = os.path.join(rdir, "genesets", f"{coll}.gmt")
        if os.path.exists(out) and os.path.getsize(out) > 0:
            log(f"  present: {coll}.gmt")
            ok[coll] = True
            continue
        ok[coll] = False
        if coll not in GENESET_SOURCES:
            log(f"  {coll}: no download source known; put your own {coll}.gmt in {os.path.join(rdir, 'genesets')}")
            continue
        for kind, lib in GENESET_SOURCES[coll]:
            url = ENRICHR.format(lib) if kind == "enrichr" else MSIGDB.format(lib)
            raw = os.path.join(rdir, "genesets", "raw", f"{lib}.txt")
            if _save(url, raw, log, kind="gmt"):
                shutil.copyfile(raw, out)
                log(f"  {coll}: {lib}")
                ok[coll] = True
                break
    if gnomad:
        log("gene weights")
        ok["gnomad"] = _save(GNOMAD, os.path.join(rdir, "weights", "gnomad.v4.1.constraint_metrics.tsv"), log)
    with open(os.path.join(rdir, "SOURCES.json"), "w") as fh:
        json.dump({"downloaded": ok, "msigdb": MSIGDB, "msigdb_targets": MSIGDB_TARGETS, "targetscan": TARGETSCAN,
                   "gnomad": GNOMAD, "genesets": GENESET_SOURCES}, fh, indent=1)
    return ok


# ---------------------------------------------------------------------------------------------- assembled resources
@dataclass
class Resources:
    genes: pd.Index
    maps: dict                      # name -> DataFrame(mkey, gene)
    collections: dict               # name -> list of (set name, genes)
    weights: dict                   # name -> np.ndarray over genes
    info: dict = field(default_factory=dict)


def load_resources(rdir, maps=None, collections=None, weights=None, evidence_maps=True, log=print):
    """Read everything in rdir; optionally keep only the named maps, collections and weights."""
    if not os.path.isdir(rdir):
        raise SystemExit(f"resources folder {rdir} not found (create it with: mirburden fetch-resources --dir {rdir})")
    M = build_target_maps(rdir, evidence_maps=evidence_maps)
    C = build_collections(rdir)
    if maps:
        miss = [m for m in maps if m not in M]
        if miss:
            raise SystemExit(f"target map(s) {miss} not found; available: {', '.join(M) or 'none'}")
        M = {k: v for k, v in M.items() if k in maps}
    if collections:
        miss = [c for c in collections if c.upper() not in C]
        if miss:
            raise SystemExit(f"collection(s) {miss} not found; available: {', '.join(C) or 'none'}")
        C = {k: v for k, v in C.items() if k in [c.upper() for c in collections]}
    if not M:
        raise SystemExit(f"no target map found in {os.path.join(rdir, 'targets')} (see the README: Resources)")
    if not C:
        raise SystemExit(f"no gene-set collection (*.gmt) found in {os.path.join(rdir, 'genesets')}")
    genes = pd.Index(sorted(set().union(*[set(g) for rows in C.values() for _, g in rows])))
    W = build_weights(rdir, genes)
    if weights:
        miss = [w for w in weights if w.upper() not in W]
        if miss:
            raise SystemExit(f"gene weight(s) {miss} not found; available: {', '.join(W)}")
        W = {k: v for k, v in W.items() if k in [w.upper() for w in weights]}
    log(f"resources: {len(M)} target maps ({', '.join(M)}), {len(C)} collections ({', '.join(f'{k} {len(v)}' for k, v in C.items())}), "
        f"{len(W)} gene weights ({', '.join(W)}), {len(genes)} genes")
    return Resources(genes=genes, maps=M, collections=C, weights=W)
