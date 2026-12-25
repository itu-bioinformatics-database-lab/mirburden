"""The outcome-free mode: pathway burden scores from the miRNA matrix alone, and the optional analyses."""
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp

from mirburden.demo import make_demo
from mirburden.profile import bh, curveball


def _run(args):
    r = subprocess.run([sys.executable, "-m", "mirburden"] + args, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r


def test_only_a_mirna_matrix_is_needed(tmp_path):
    p = make_demo(str(tmp_path / "d"), n=100)
    out = tmp_path / "prof"
    _run(["profile", "--mirna", p["mirna"], "--scale", "abundance", "--resources", p["resources"], "--out", str(out)])
    S = pd.read_csv(out / "pathway_scores.tsv", sep="\t", index_col=0)
    M = pd.read_csv(p["mirna"], index_col=0)
    assert list(S.index) == list(M.index) and S.shape[1] >= 5
    assert np.allclose(S.mean(), 0, atol=1e-3) and np.allclose(S.std(ddof=0), 1, atol=1e-3)   # standardized on all samples
    T = pd.read_csv(out / "person_top_pathways.tsv", sep="\t")
    assert T.groupby("sample").size().max() == 10 and T["top_mirnas"].notna().all()
    for f in ("pathways.tsv", "pca.tsv", "pathway_scores_raw.tsv", "REPORT.md", "figures/pca.png", "figures/heatmap_top_pathways.png"):
        assert (out / f).exists(), f
    s = json.load(open(out / "summary.json"))
    assert list(s["configurations"]) == ["demo_experimental@1|GOBP|UNIFORM|SUM"]       # the paper's default rules


def test_reference_group_and_all_analyses(tmp_path):
    p = make_demo(str(tmp_path / "d"), n=120)
    ann = pd.read_csv(p["outcome"]).merge(pd.read_csv(p["covariates"]), on="sample")
    ann.to_csv(tmp_path / "ann.csv", index=False)
    out = tmp_path / "prof"
    r = _run(["profile", "--mirna", p["mirna"], "--scale", "abundance", "--resources", p["resources"], "--out", str(out),
              "--annotation", str(tmp_path / "ann.csv"), "--reference", "diagnosis=control", "--compare", "diagnosis",
              "--compare-order", "control", "case", "--correlate", "age", "--adjust-for", "age", "sex",
              "--clusters", "auto", "--rewired", "5", "--platform", "sequencing"])
    S = pd.read_csv(out / "pathway_scores.tsv", sep="\t", index_col=0)
    ctrl = ann.set_index("sample").loc[S.index, "diagnosis"] == "control"
    assert np.allclose(S[ctrl.values].mean(), 0, atol=1e-3)                             # 0 = the reference average
    C = pd.read_csv(out / "group_comparison.tsv", sep="\t")
    assert {"auc", "adjusted_difference", "p", "fdr", "p_specificity"} <= set(C.columns)
    assert (C.fdr < 0.05).sum() > 0                                                     # the planted effect is found
    A = pd.read_csv(out / "trait_associations.tsv", sep="\t")
    assert (A.adjusted_for == "sex_M").all()                                            # a trait is not adjusted for itself
    assert (out / "clusters.tsv").exists() and (out / "clusters_by_group.tsv").exists()
    s = json.load(open(out / "summary.json"))
    sec = s["configurations"]["demo_experimental@1|GOBP|UNIFORM|LOGSUM"]                # --platform sequencing -> LOGSUM
    assert sec["compare"]["specificity"]["rewired_maps"] == 5
    assert "Specificity" in open(out / "REPORT.md").read()


def test_every_configuration_on_request(tmp_path):
    p = make_demo(str(tmp_path / "d"), n=80)
    out = tmp_path / "prof"
    _run(["profile", "--mirna", p["mirna"], "--scale", "abundance", "--resources", p["resources"], "--out", str(out),
          "--all-configurations", "--no-figures"])
    I = pd.read_csv(out / "configurations.tsv", sep="\t")
    s = json.load(open(out / "summary.json"))
    assert len(I) == len(s["configurations"]) and len(I) >= 2 * 3 * 1 * 2 * 4      # maps x dilutions x collections x weights x rules
    for f in I.folder:
        assert (out / f / "pathway_scores.tsv.gz").exists()


def test_profile_scores_equal_the_run_formula_scores(tmp_path):
    """A configuration scored by 'profile' (reference = all samples) is the same computation as in the final model of 'run'."""
    p = make_demo(str(tmp_path / "d"), n=120)
    res = tmp_path / "res"
    _run(["run", "--mirna", p["mirna"], "--scale", "abundance", "--outcome", p["outcome"], "--outcome-column", "diagnosis",
          "--case", "case", "--resources", p["resources"], "--out", str(res), "--preset", "quick", "--workers", "1",
          "--save-scores", "members"])
    f = json.load(open(res / "formula.json"))["formula"]
    out = tmp_path / "prof"
    _run(["profile", "--mirna", p["mirna"], "--scale", "abundance", "--resources", p["resources"], "--out", str(out),
          "--configuration", f, "--no-figures"])
    A = pd.read_csv(res / "person_pathway_scores.tsv", sep="\t", index_col=0)
    B = pd.read_csv(out / "pathway_scores.tsv", sep="\t", index_col=0)
    common = [c for c in A.columns if c in B.columns]
    assert len(common) >= 0.9 * A.shape[1]
    assert np.allclose(A[common].values, B.loc[A.index, common].values, atol=1e-3)
    idx = pd.read_csv(res / "scores" / "index.tsv", sep="\t")
    assert len(idx) >= 1 and all((res / "scores" / x).exists() for x in idx.file)


def test_curveball_keeps_both_degree_sequences():
    rng = np.random.default_rng(0)
    A = sp.csr_matrix((rng.random((40, 300)) < 0.05).astype(np.float32))
    R = curveball(A, seed=3)
    assert np.array_equal(np.asarray(A.sum(1)).ravel(), np.asarray(R.sum(1)).ravel())
    assert np.array_equal(np.asarray(A.sum(0)).ravel(), np.asarray(R.sum(0)).ravel())
    assert (A != R).nnz > 0


def test_benjamini_hochberg():
    from scipy.stats import false_discovery_control
    p = np.random.default_rng(1).random(200) ** 3
    assert np.allclose(bh(p), false_discovery_control(p))
