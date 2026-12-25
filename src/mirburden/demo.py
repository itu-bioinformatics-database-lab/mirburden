"""A synthetic cohort and synthetic resources in the real file formats, for a first run and for the tests."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd


def make_demo(out, n=300, n_mirna=120, n_genes=2000, n_sets=160, seed=7, signal=0.55):
    rng = np.random.default_rng(seed)
    genes = [f"GENE{i}" for i in range(n_genes)]
    mirnas = []
    for i in range(n_mirna):
        num = 100 + 3 * i
        mirnas.append(f"hsa-miR-{num}-5p" if i % 3 else f"hsa-let-7{chr(97 + i % 8)}-{['5p', '3p'][i % 2]}" if i < 16 else f"hsa-miR-{num}-3p")
    mirnas = list(dict.fromkeys(mirnas))
    # target maps: an 'experimental' map and a 'predicted' map that shares half of its pairs
    deg = np.clip(rng.lognormal(4.2, 0.8, len(mirnas)).astype(int), 10, 600)
    # gene sets of two collections; the first three GOBP sets carry the planted effect
    sets = {}
    for coll, k in (("GOBP", n_sets), ("KEGG", n_sets // 2)):
        rows = []
        for j in range(k):
            size = int(rng.integers(15, 200))
            rows.append((f"{coll}_SET_{j}", list(rng.choice(genes, size, replace=False))))
        sets[coll] = rows
    truth_genes = sorted({g for _, gs in sets["GOBP"][:3] for g in gs})
    tg_idx = np.array([int(g[4:]) for g in truth_genes])
    drivers = set(rng.choice(len(mirnas), 10, replace=False).tolist())
    exp_pairs = []
    for i, (m, d) in enumerate(zip(mirnas, deg)):
        if i in drivers:                   # driver miRNAs target the planted pathways preferentially (60% of their targets)
            k = min(int(0.6 * d), len(tg_idx))
            gi = np.concatenate([rng.choice(tg_idx, k, replace=False), rng.choice(n_genes, d - k, replace=False)])
        else:
            gi = rng.choice(n_genes, d, replace=False)
        exp_pairs += [(m, genes[g]) for g in gi]
    E = pd.DataFrame(exp_pairs, columns=["miRNA", "gene"]).drop_duplicates()
    keep = E.sample(frac=0.5, random_state=seed)
    extra = pd.DataFrame([(m, genes[g]) for m in mirnas for g in rng.choice(n_genes, 60, replace=False)], columns=["miRNA", "gene"])
    Pm = pd.concat([keep, extra]).drop_duplicates()
    # miRNA abundance (counts per million) with a planted pathway burden effect
    mu = rng.normal(5, 2, len(mirnas))
    L = mu[None, :] + rng.normal(0, 1.0, (n, len(mirnas))) + rng.normal(0, 0.6, (n, 1)) * rng.normal(0, 0.5, (1, len(mirnas)))
    X = np.clip(2 ** L - 1, 0, None)
    gpos = {g: i for i, g in enumerate(genes)}
    mpos = {m: i for i, m in enumerate(mirnas)}
    A = np.zeros((len(mirnas), n_genes))
    for m, g in zip(E.miRNA, E.gene):
        A[mpos[m], gpos[g]] = 1
    truth = [s for s in sets["GOBP"][:3]]
    burden = np.zeros(n)
    Z = (L - L.mean(0)) / L.std(0)
    for _, gs in truth:
        idx = [gpos[g] for g in gs]
        w = A[:, idx].sum(1)
        s = Z @ w
        burden += (s - s.mean()) / s.std()
    age = rng.normal(70, 8, n)
    sex = rng.integers(0, 2, n)
    lin = signal * burden + 0.04 * (age - 70) + rng.normal(0, 1.2, n)
    y = (lin > np.quantile(lin, 0.55)).astype(int)
    ids = [f"S{i:04d}" for i in range(n)]
    d = os.path.join(out, "data")
    r = os.path.join(out, "resources")
    for sub in ("targets", "genesets", "weights"):
        os.makedirs(os.path.join(r, sub), exist_ok=True)
    os.makedirs(d, exist_ok=True)
    pd.DataFrame(np.round(X, 3), index=ids, columns=mirnas).rename_axis("sample").to_csv(os.path.join(d, "mirna.csv"))
    pd.DataFrame({"sample": ids, "diagnosis": np.where(y == 1, "case", "control")}).to_csv(os.path.join(d, "outcome.csv"), index=False)
    pd.DataFrame({"sample": ids, "age": np.round(age, 1), "sex": np.where(sex == 1, "F", "M")}).to_csv(os.path.join(d, "covariates.csv"), index=False)
    E.to_csv(os.path.join(r, "targets", "demo_experimental.tsv"), sep="\t", index=False)
    Pm.to_csv(os.path.join(r, "targets", "demo_predicted.tsv"), sep="\t", index=False)
    for coll, rows in sets.items():
        with open(os.path.join(r, "genesets", f"{coll}.gmt"), "w") as fh:
            for name, gs in rows:
                fh.write(name + "\tdemo\t" + "\t".join(gs) + "\n")
    lo = np.round(rng.uniform(0.1, 2.0, n_genes), 3)
    pd.DataFrame({"gene": genes, "lof.oe_ci.upper": lo, "mane_select": "true", "canonical": "true"}).to_csv(
        os.path.join(r, "weights", "demo_constraint_metrics.tsv"), sep="\t", index=False)
    new = os.path.join(out, "new_samples")
    os.makedirs(new, exist_ok=True)
    pd.DataFrame(np.round(X[:25], 3), index=[f"NEW{i:03d}" for i in range(25)], columns=mirnas).rename_axis("sample").to_csv(
        os.path.join(new, "mirna.csv"))
    return dict(mirna=os.path.join(d, "mirna.csv"), outcome=os.path.join(d, "outcome.csv"), covariates=os.path.join(d, "covariates.csv"),
                resources=r, new_mirna=os.path.join(new, "mirna.csv"))
