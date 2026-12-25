import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd


def test_demo_runs_and_scores(tmp_path):
    out = tmp_path / "demo"
    r = subprocess.run([sys.executable, "-m", "mirburden", "demo", "--out", str(out), "--samples", "160", "--preset", "fast",
                        "--workers", "1"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    res = out / "results"
    for f in ("REPORT.md", "performance.tsv", "comparisons.tsv", "configurations.tsv", "person_risk.tsv", "person_pathway_scores.tsv",
              "person_pathway_scores_best_formula.tsv", "person_ensemble_pathway_contributions.tsv",
              "best_formula_pathway_coefficients.tsv", "predictions_out_of_fold.tsv", "model.pkl", "formula.json", "figures/performance.png"):
        assert (res / f).exists(), f
    perf = pd.read_csv(res / "performance.tsv", sep="\t").set_index("model")
    assert 0.5 < perf.loc["miRBurden ensemble", "value"] <= 1.0
    s = json.load(open(res / "summary.json"))
    assert s["samples"] == 160 and s["configurations"] > 10
    pr = pd.read_csv(out / "new_samples_scored" / "predictions.tsv", sep="\t", index_col=0)
    assert len(pr) == 25 and np.isfinite(pr.values).all()
    assert {"miRBurden ensemble", "miRBurden formula", "miRBurden best formula"} <= set(pr.columns)
    for f in ("pathway_scores_best_formula.tsv", "ensemble_pathway_contributions.tsv"):
        assert (out / "new_samples_scored" / f).exists(), f
    D = pd.read_csv(out / "new_samples_scored" / "ensemble_pathway_contributions.tsv", sep="\t", index_col=0)
    assert np.allclose(D["ensemble_risk"], pr.loc[D.index, "miRBurden ensemble"], atol=1e-4)


def test_scoring_reproduces_the_fitted_formula(tmp_path):
    from mirburden.model import load_model, predict
    from mirburden.data import read_mirna
    out = tmp_path / "demo"
    subprocess.run([sys.executable, "-m", "mirburden", "demo", "--out", str(out), "--samples", "150", "--preset", "fast", "--workers", "1"],
                   check=True, capture_output=True)
    model = load_model(out / "results" / "model.pkl")
    K, _ = read_mirna(out / "data" / "mirna.csv", scale="abundance", log=lambda *a: None)
    X = K[model["keys"]].values
    preds, F, _, extra = predict(model, X)
    S = pd.read_csv(out / "results" / "person_pathway_scores.tsv", sep="\t", index_col=0)
    assert np.allclose(F, S.loc[K.index].values, atol=1e-3)
    # the best formula is kept in the model and gives the same pathway scores as in the run
    B = pd.read_csv(out / "results" / "person_pathway_scores_best_formula.tsv", sep="\t", index_col=0)
    assert np.allclose(extra["best_scores"], B.loc[K.index].values, atol=1e-3)
    bm = model["final"]["best_formula"]
    assert np.allclose(preds["miRBurden best formula"], bm["intercept"] + extra["best_scores"] @ bm["coef"])
    # the pathway contributions add up exactly to the ensemble risk, in the run and for scored samples
    D, const = extra["ensemble_contrib"]
    assert np.allclose(D.values.sum(1) + const, preds["miRBurden ensemble"], atol=1e-8)
    R = pd.read_csv(out / "results" / "person_ensemble_pathway_contributions.tsv", sep="\t", index_col=0)
    assert np.allclose(R.loc[K.index, "ensemble_risk_final_model"], preds["miRBurden ensemble"], atol=1e-4)
    best = json.load(open(out / "results" / "formula.json"))["best_formula_after_the_fact"]
    assert bm["cid"] == best


def test_scope_and_preprocessing_options(tmp_path):
    """The researcher's choices are honoured and recorded: folds, repeats, dilutions, scoring rules, expression filter."""
    from mirburden.demo import make_demo
    from mirburden.model import load_model
    p = make_demo(str(tmp_path / "d"), n=120)
    out = tmp_path / "res"
    r = subprocess.run([sys.executable, "-m", "mirburden", "run", "--mirna", p["mirna"], "--outcome", p["outcome"],
                        "--outcome-column", "diagnosis", "--case", "case", "--covariates", p["covariates"],
                        "--resources", p["resources"], "--out", str(out), "--scale", "abundance",
                        "--min-expression", "1", "--min-samples", "0.2", "--dilutions", "0", "1", "--scoring", "sum", "zsum",
                        "--folds", "5", "--repeats", "2", "--top-library", "20", "--workers", "1"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    s = json.load(open(out / "summary.json"))
    st = s["settings"]
    assert st["folds"] == 5 and st["repeats"] == 2 and st["dilutions"] == [0.0, 1.0] and st["scoring"] == ["SUM", "ZSUM"]
    assert st["top_library"] == 20 and st["preprocessing"]["min_expression"] == 1.0
    C = pd.read_csv(out / "configurations.tsv", sep="\t")
    assert set(C.scoring) <= {"SUM", "ZSUM"} and set(C.dilution) <= {0.0, 1.0}
    R = pd.read_csv(out / "performance_over_repeats.tsv", sep="\t")
    assert (R.repeats == 2).all() and {"miRBurden ensemble", "miRNA ridge", "miRBurden hybrid (pathways + miRNAs)"} <= set(R.model)
    E = pd.read_csv(out / "performance_each_repeat.tsv", sep="\t")
    assert set(E.seed) == {1, 2}
    rep = open(out / "REPORT.md").read()
    assert "## Settings of this run" in rep and "5-fold cross-validation, 2 repeat(s)" in rep
    assert "results:" in r.stdout and "model.pkl" in r.stdout          # the summary printed at the end
    m = load_model(out / "model.pkl")
    assert m["settings"]["folds"] == 5 and "hybrid" in m["final"] and "hybrid_covariates" in m["final"]
    sc = subprocess.run([sys.executable, "-m", "mirburden", "score", "--model", str(out / "model.pkl"), "--mirna", p["new_mirna"],
                         "--scale", "abundance", "--out", str(tmp_path / "sc")], capture_output=True, text=True)
    assert sc.returncode == 0, sc.stdout[-2000:] + sc.stderr[-2000:]
    pr = pd.read_csv(tmp_path / "sc" / "predictions.tsv", sep="\t", index_col=0)
    assert {"miRBurden ensemble", "miRBurden formula", "miRBurden best formula", "miRBurden hybrid (pathways + miRNAs)"} <= set(pr.columns)
    assert np.isfinite(pr.values).all()


def test_check_estimates_run_time(tmp_path):
    from mirburden.demo import make_demo
    p = make_demo(str(tmp_path / "d"), n=80)
    r = subprocess.run([sys.executable, "-m", "mirburden", "check", "--mirna", p["mirna"], "--outcome", p["outcome"],
                        "--outcome-column", "diagnosis", "--case", "case", "--resources", p["resources"], "--preset", "quick",
                        "--workers", "1"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "estimated run time" in r.stdout and "preset 'quick'" in r.stdout
