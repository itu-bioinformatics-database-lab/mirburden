"""miRNA names: canonical keys and matching of measured features to target-map keys (rules of the paper)."""
from __future__ import annotations

import gzip
import os
import re


def mkey(name):
    """Canonical key of a miRNA name: lower case, no species prefix, 'mir-'/'let-' normalised."""
    s = re.sub(r"\s+", "", str(name)).strip().lower()
    s = re.sub(r"^(hsa|has)[-_.]", "", s)
    s = s.replace("_", "-")
    s = re.sub(r"^microrna-?", "mir-", s)
    s = re.sub(r"^mir(?=\d)", "mir-", s)
    s = re.sub(r"^let(?=\d)", "let-", s)
    s = re.sub(r"\.\d+$", "", s)
    return s


def split_feature(name):
    """A probe name may combine miRNAs ('hsa-miR-302a+hsa-miR-302b', 'miR-17/20a')."""
    parts = [p for p in re.split(r"[+;,]|/(?=(?:hsa-|mir|let|\d))", str(name)) if p.strip()]
    out, prefix = [], None
    for p in parts:
        k = mkey(p)
        if re.match(r"^\d", k) and prefix:
            k = prefix + k
        m = re.match(r"^((?:mir|let)-)", k)
        if m:
            prefix = m.group(1)
        out.append(k)
    return out


def match_feature(feature, rkeys):
    """Measured feature -> list of (resource key, rule). rkeys: dict key -> number of targets."""
    hits = []
    for k in split_feature(feature):
        star = k.endswith("*")
        k = k.rstrip("*")
        base = re.sub(r"-(5p|3p)$", "", k)
        if k in rkeys:
            hits.append((k, "exact" if not star else "star_exact"))
        elif k != base and base in rkeys:
            hits.append((base, "arm_dropped"))
        elif k == base:
            c = [base + a for a in ("-5p", "-3p") if base + a in rkeys]
            if len(c) == 1:
                hits.append((c[0], "arm_added"))
            elif len(c) == 2:
                if star:
                    hits.append((min(c, key=lambda x: rkeys[x]), "arm_ambiguous_star_minor"))
                else:
                    hits.append((max(c, key=lambda x: rkeys[x]), "arm_ambiguous_major"))
    return hits


def explode_names(names):
    """'hsa-miR-1237-5p/4488' -> one key per part."""
    return [split_feature(n) for n in names]


# ---------------------------------------------------------------------------------------------- the shared unit
# miRNA stem (number + letter, e.g. mir-21, let-7a); arms and paralogous precursors are summed on the linear scale,
# so that every platform and every target database meet on the same keys (as in the paper).
_STEM = re.compile(r"^(mir|let)-?(\d+[a-z]?)(?=$|[-._])")


def stems_of(name):
    out = []
    for p in re.split(r"[_/;,+|]|\s+", str(name)):
        p = p.strip().lower()
        if not p:
            continue
        p = re.sub(r"^(hsa|mmu|rno)-", "", p)
        m = _STEM.match(p)
        if m:
            out.append(f"{m.group(1)}-{m.group(2)}")
    return sorted(set(out))


def build_canon(feature_lists):
    """Union-find over stems: a probe measuring two stems (e.g. 'hsa-miR-20a_hsa-miR-20b') defines one key."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for feats in feature_lists:
        for f in feats:
            st = stems_of(f)
            for s in st:
                find(s)
            for s in st[1:]:
                parent[find(s)] = find(st[0])
    groups = {}
    for s in list(parent):
        groups.setdefault(find(s), []).append(s)
    canon = {}
    for mem in groups.values():
        key = "+".join(sorted(mem))
        for s in mem:
            canon[s] = key
    return canon


def key_of(name, canon):
    st = stems_of(name)
    if not st:
        return None
    return canon.get(st[0], st[0])


# ---------------------------------------------------------------------------------------------- miRBase accessions
# Many platforms and GEO series matrices label miRNAs by miRBase accession (MIMAT0000062 = hsa-let-7a-5p). A table of
# human, mouse and rat accessions with their names in the last miRBase release that lists them (release 22) ships with
# the package (data/mirbase_accessions.tsv.gz, built from miRBase's release history).
_ACC = re.compile(r"^(MIMAT\d{7}|MI\d{7})(?:[._-].*)?$", re.I)
_ACC_TABLE = None


def accession_table():
    global _ACC_TABLE
    if _ACC_TABLE is None:
        path = os.path.join(os.path.dirname(__file__), "data", "mirbase_accessions.tsv.gz")
        table = {}
        with gzip.open(path, "rt") as fh:
            next(fh)
            for line in fh:
                p = line.rstrip("\n").split("\t")
                if len(p) >= 2:
                    table[p[0].upper()] = p[1]
        _ACC_TABLE = table
    return _ACC_TABLE


def translate_accessions(names):
    """Replace miRBase accessions (MIMAT..., MI..., with or without a version suffix) by miRNA names.
    Returns (new names, number translated, number of accessions not in the table)."""
    out, done, unknown = [], 0, 0
    table = None
    for n in names:
        m = _ACC.match(str(n).strip())
        if not m:
            out.append(n)
            continue
        table = table or accession_table()
        name = table.get(m.group(1).upper())
        if name is None:
            unknown += 1
            out.append(n)
        else:
            done += 1
            out.append(name)
    return out, done, unknown
