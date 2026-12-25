"""Readers of the distributed resource formats (small files written in each format)."""
import gzip
import io
import zipfile

import numpy as np
import pandas as pd

from mirburden.resources import build_collections, build_target_maps, build_weights, read_loeuf


def _write_resources(r):
    t = r / "targets"
    t.mkdir(parents=True)
    rng = np.random.default_rng(0)
    genes = [f"G{i}" for i in range(400)]
    mirs = [f"hsa-miR-{100 + i}-5p" for i in range(30)]
    rows = []
    for m in mirs:
        for g in rng.choice(genes, 40, replace=False):
            exp = rng.choice(["Luciferase reporter assay//Western blot", "CLIP-Seq", "Microarray", "qRT-PCR"])
            sup = "Functional MTI" if "reporter" in exp.lower() else "Functional MTI (Weak)"
            rows.append(dict(**{"miRTarBase ID": "MIRT1", "miRNA": m, "Species (miRNA)": "Homo sapiens", "Target Gene": g,
                                "Target Gene (Entrez ID)": "1", "Species (Target Gene)": "Homo sapiens", "Experiments": exp,
                                "Support Type": sup, "References (PMID)": "1"}))
    rows.append(dict(rows[0], **{"Support Type": "Non-Functional MTI", "Target Gene": "NOTUSED"}))
    pd.DataFrame(rows).to_csv(t / "miRTarBase_v10_hsa_MTI.csv", index=False)
    tb = pd.DataFrame([dict(species="Homo sapiens", mirna_name=r_["miRNA"], gene_name=r_["Target Gene"],
                            experimental_method=rng.choice(["HITS-CLIP", "Luciferase Reporter Assay"]), tissue="Brain", cell_line="NA",
                            cell_type="neuron", confidence=1) for r_ in rows[: len(rows) // 2]]
                      + [dict(species="Homo sapiens", mirna_name=m, gene_name=g, experimental_method="HITS-CLIP", tissue="Liver",
                              cell_line="HepG2", cell_type="NA", confidence=1) for m in mirs for g in rng.choice(genes, 10, replace=False)])
    with gzip.open(t / "TarBase_v9_hsa.tsv.gz", "wt") as fh:
        tb.to_csv(fh, sep="\t", index=False)
    S = pd.DataFrame([{"Transcript ID": "T", "Gene Symbol": g, "miRNA family": "miR-100-5p", "Species ID": 9606,
                       "Representative miRNA": "hsa-miR-100-5p", "Cumulative weighted context++ score": -0.3} for g in genes[:120]])
    buf = io.StringIO()
    S.to_csv(buf, sep="\t", index=False)
    with zipfile.ZipFile(t / "Summary_Counts.default_predictions.txt.zip", "w") as z:
        z.writestr("Summary_Counts.default_predictions.txt", buf.getvalue())
    gdir = r / "genesets"
    gdir.mkdir()
    with open(gdir / "GOBP.gmt", "w") as fh:
        for j in range(40):
            fh.write(f"SET{j}\tna\t" + "\t".join(rng.choice(genes, 30, replace=False)) + "\n")
    w = r / "weights"
    (w / "screens").mkdir(parents=True)
    pd.DataFrame({"gene": genes, "lof.oe_ci.upper": rng.uniform(0.1, 2, len(genes)), "mane_select": "true", "canonical": "true"}).to_csv(
        w / "gnomad.v4.1.constraint_metrics.tsv", sep="\t", index=False)
    pd.DataFrame({"Gene": genes, "Phenotype": rng.normal(size=len(genes))}).to_csv(w / "screens" / "neuron_survival.csv", index=False)
    return genes


def test_formats(tmp_path):
    genes = _write_resources(tmp_path)
    M = build_target_maps(str(tmp_path))
    assert {"mirtarbase_v10_all", "mirtarbase_v10_strong", "tarbase_all", "consensus_mirtarbase_tarbase", "targetscan"} <= set(M)
    assert "NOTUSED" not in set(M["mirtarbase_v10_all"].gene)
    assert M["mirtarbase_v10_strong"].shape[0] < M["mirtarbase_v10_all"].shape[0]
    C = build_collections(str(tmp_path))
    assert len(C["GOBP"]) == 40
    W = build_weights(str(tmp_path), pd.Index(sorted(genes)))
    assert {"UNIFORM", "CONSTRAINT", "CRISPR_NEURON_SURVIVAL"} <= set(W)
    lo = read_loeuf(str(tmp_path / "weights" / "gnomad.v4.1.constraint_metrics.tsv"))
    assert len(lo) == len(genes)
