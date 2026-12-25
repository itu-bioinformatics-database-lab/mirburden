"""Tables, figures and the run report."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import __version__, stats
from .engine import HYBRID, HYBRID_C, parse_cid

REF_LEVELS = {"map": ("consensus_mirtarbase_tarbase", "targetscan"), "dilution": (0.0,), "collection": ("KEGG",),
              "weight": ("UNIFORM",), "scoring": ("SUM",)}
MAIN_MODELS = ["miRBurden ensemble", "miRBurden selected formula", HYBRID, "miRNA ridge"]


def _fmt(x, d=3):
    return "" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


def performance_table(an):
    c, P, y, f = an.c, an.P, an.c.y, an.folds
    rows = []
    for name, p in P.items():
        p = np.asarray(p, float)
        if np.isfinite(p).sum() < 10:
            continue
        if c.kind == "binary":
            a, lo, hi = stats.auc_ci(y, p)
            row = dict(model=name, metric="AUC", value=a, ci_low=lo, ci_high=hi, **stats.binary_metrics(y, p, f))
        else:
            r, lo, hi = stats.spearman_ci(y, p)
            row = dict(model=name, metric="Spearman rho", value=r, ci_low=lo, ci_high=hi)
        row["n"] = int(np.isfinite(p).sum())
        rows.append(row)
    T = pd.DataFrame(rows)
    T["note"] = np.where(T.model.str.contains("after the fact"), "optimistic reference: chosen after seeing the held-out results", "")
    return T


def comparison_table(an):
    c, P, y = an.c, an.P, an.c.y
    pairs = [("miRBurden ensemble", "miRNA ridge"), ("miRBurden selected formula", "miRNA ridge"),
             ("miRBurden ensemble", "miRBurden selected formula"), (HYBRID, "miRNA ridge"), (HYBRID, "miRBurden ensemble")]
    if c.C is not None:
        pairs += [("miRBurden ensemble + covariates", "miRNA ridge + covariates"), ("miRBurden ensemble + covariates", "Covariates only"),
                  ("miRBurden selected formula + covariates", "miRNA ridge + covariates"), ("miRNA ridge + covariates", "Covariates only"),
                  (HYBRID_C, "miRNA ridge + covariates"), (HYBRID_C, "miRBurden ensemble + covariates")]
    rows = []
    for a, b in pairs:
        if a in P and b in P:
            t = stats.paired_auc_test(y, P[a], P[b]) if c.kind == "binary" else stats.paired_spearman_test(y, P[a], P[b])
            rows.append(dict(model=a, reference=b, **t))
    T = pd.DataFrame(rows)
    T["scale"] = "AUC difference (DeLong)" if c.kind == "binary" else "Spearman difference / 2, AUC scale (bootstrap)"
    return T


def configurations_table(an):
    rows = []
    for q, o in an.G.items():
        m, alpha, coll, w, M = parse_cid(q)
        rows.append(dict(configuration=q, target_map=m, dilution=alpha, collection=coll, gene_weight=w, scoring=M,
                         out_of_fold_metric=o["metric"], mean_training_loo_error=float(np.nanmean(o["mse"])),
                         pathways=o["npw"], ensemble_weight=an.stack_w.get(q, 0.0),
                         selected_in_folds=sum(1 for x in an.choice if x == q)))
    T = pd.DataFrame(rows).sort_values("out_of_fold_metric", ascending=False)
    ref = stats.metric(an.c.y, an.P["miRNA ridge"], an.c.kind)
    T["beats_mirna_ridge"] = T.out_of_fold_metric > ref
    return T


def design_table(C):
    """Paired effect of each design choice: configurations that differ only in that choice (paper's design rules)."""
    fields = {"map": "target_map", "dilution": "dilution", "collection": "collection", "weight": "gene_weight", "scoring": "scoring"}
    rows = []
    for key, col in fields.items():
        others = [v for v in fields.values() if v != col]
        levels = list(pd.unique(C[col]))
        if len(levels) < 2:
            continue
        ref = next((r for r in REF_LEVELS[key] if r in levels), C[col].value_counts().index[0])
        W = C.pivot_table(index=others, columns=col, values="out_of_fold_metric", aggfunc="first")
        for lev in levels:
            if lev == ref or lev not in W or ref not in W:
                continue
            d = (W[lev] - W[ref]).dropna()
            if len(d):
                rows.append(dict(choice=key, level=lev, reference=ref, mean_change=float(d.mean()), pairs=int(len(d)),
                                 share_better=float((d > 0).mean())))
    return pd.DataFrame(rows)


def person_tables(an):
    c = an.c
    risk_name = "miRBurden ensemble + covariates" if c.C is not None else "miRBurden ensemble"
    r = np.asarray(an.P[risk_name], float)
    q = pd.qcut(pd.Series(r).rank(method="first"), 5, labels=False) + 1
    fm = an.final["formula"]
    F = an.formula_scores.values
    contrib = F * fm["coef"][None, :]
    top = np.argsort(-contrib, axis=1)[:, :3]
    R = pd.DataFrame({"sample": c.samples, "outcome": c.y.astype(int) if c.kind == "binary" else c.y,
                      "risk_out_of_fold": r, "risk_quintile": q.values,
                      **{f"top_pathway_{j + 1}": [fm["pathways"][i] for i in top[:, j]] for j in range(min(3, top.shape[1]))}})
    R.attrs["risk_model"] = risk_name
    return R


def figures(an, outdir, perf, C, D, R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200,
                         "savefig.bbox": "tight", "font.family": "DejaVu Sans"})
    os.makedirs(outdir, exist_ok=True)
    c, P, y = an.c, an.P, an.c.y
    blue, grey, orange = "#1f5fa8", "#7a7a7a", "#d0641a"
    # 1. performance
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    if c.kind == "binary":
        from sklearn.metrics import roc_curve
        for name, col, ls in (("miRBurden ensemble", blue, "-"), ("miRBurden selected formula", blue, "--"), (HYBRID, orange, ":"),
                              ("miRNA ridge", grey, "-")):
            p = np.asarray(P[name], float)
            ok = np.isfinite(p)
            fpr, tpr, _ = roc_curve(y[ok], p[ok])
            ax.plot(fpr, tpr, color=col, ls=ls, lw=1.6, label=f"{name} ({stats.auc(y[ok], p[ok]):.3f})")
        ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.8)
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title("Out-of-fold ROC curves (AUC)", loc="left")
        ax.legend(frameon=False, fontsize=7, loc="lower right")
    else:
        v = perf.set_index("model").loc[[m for m in MAIN_MODELS if m in perf.model.values]]
        cmap = {"miRBurden ensemble": blue, "miRBurden selected formula": blue, HYBRID: orange, "miRNA ridge": grey}
        ax.barh(range(len(v)), v.value, color=[cmap[m] for m in v.index], xerr=[v.value - v.ci_low, v.ci_high - v.value], capsize=2)
        ax.set_yticks(range(len(v)), v.index)
        ax.set_xlabel("Out-of-fold Spearman correlation (95% CI)")
        ax.set_title("Performance", loc="left")
    fig.savefig(os.path.join(outdir, "performance.png"))
    plt.close(fig)
    # 2. landscape of configurations
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    ax.hist(C.out_of_fold_metric.dropna(), bins=40, color="#c9d6e8", edgecolor="white")
    lab = "AUC" if c.kind == "binary" else "Spearman"
    for name, col, ls in (("miRNA ridge", grey, "-"), ("miRBurden ensemble", blue, "-"), ("miRBurden selected formula", blue, "--")):
        v = stats.metric(y, P[name], c.kind)
        ax.axvline(v, color=col, ls=ls, lw=1.5, label=f"{name} {v:.3f}")
    ax.set_xlabel(f"Out-of-fold {lab} of each configuration")
    ax.set_ylabel("Configurations")
    ax.set_title(f"{len(C)} configurations; {int(C.beats_mirna_ridge.sum())} beat miRNA ridge", loc="left")
    ax.legend(frameon=False, fontsize=7)
    fig.savefig(os.path.join(outdir, "configuration_landscape.png"))
    plt.close(fig)
    # 3. design choices
    if len(D):
        Dd = D.sort_values(["choice", "mean_change"])
        fig, ax = plt.subplots(figsize=(4.6, 0.22 * len(Dd) + 1.0))
        cols = [blue if v > 0 else orange for v in Dd.mean_change]
        ax.barh(range(len(Dd)), Dd.mean_change, color=cols)
        ax.set_yticks(range(len(Dd)), [f"{r.choice}: {r.level} vs {r.reference}" for r in Dd.itertuples()], fontsize=7)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel(f"Mean change in out-of-fold {lab}\n(configurations differing only in this choice)")
        ax.set_title("Which design choices helped in this cohort", loc="left")
        fig.savefig(os.path.join(outdir, "design_choices.png"))
        plt.close(fig)
    # 4. risk quintiles
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    g = R.groupby("risk_quintile")["outcome"].mean()
    if c.kind == "binary":
        ax.bar(g.index, 100 * g.values, color=blue)
        ax.set_ylabel("Cases (%)")
    else:
        ax.bar(g.index, g.values, color=blue)
        ax.set_ylabel("Mean outcome")
    ax.set_xlabel("Out-of-fold risk quintile (1 = lowest)")
    ax.set_title("Risk stratification", loc="left")
    fig.savefig(os.path.join(outdir, "risk_quintiles.png"))
    plt.close(fig)


def repeats_tables(reps):
    """Per-repeat metrics and their summary over repeated cross-validations."""
    A = pd.concat([r["performance"][["model", "metric", "value"]].assign(repeat=r["repeat"], seed=r["seed"]) for r in reps])
    S = A.groupby("model", sort=False)["value"].agg(["mean", "std", "min", "max", "count"]).reset_index()
    S = S.rename(columns={"count": "repeats"})
    Cm = pd.concat([r["comparisons"][["model", "reference", "diff"]].assign(repeat=r["repeat"]) for r in reps])
    CS = Cm.groupby(["model", "reference"], sort=False)["diff"].agg(
        mean_difference="mean", min_difference="min", max_difference="max",
        repeats_better=lambda d: int((d > 0).sum()), repeats="count").reset_index()
    return A, S, CS


def write_all(an, out, info, repeats=None):
    os.makedirs(out, exist_ok=True)
    c = an.c
    perf = repeats[0]["performance"] if repeats else performance_table(an)
    comp = repeats[0]["comparisons"] if repeats else comparison_table(an)
    RS = None
    if repeats and len(repeats) > 1:
        RA, RS, RC = repeats_tables(repeats)
        RA.to_csv(os.path.join(out, "performance_each_repeat.tsv"), sep="\t", index=False, float_format="%.4f")
        RS.to_csv(os.path.join(out, "performance_over_repeats.tsv"), sep="\t", index=False, float_format="%.4f")
        RC.to_csv(os.path.join(out, "comparisons_over_repeats.tsv"), sep="\t", index=False, float_format="%.4f")
        RS = (RS, RC, [r["formula"] for r in repeats])
    C = configurations_table(an)
    D = design_table(C)
    R = person_tables(an)
    perf.to_csv(os.path.join(out, "performance.tsv"), sep="\t", index=False, float_format="%.4f")
    comp.to_csv(os.path.join(out, "comparisons.tsv"), sep="\t", index=False, float_format="%.4g")
    C.to_csv(os.path.join(out, "configurations.tsv"), sep="\t", index=False, float_format="%.4f")
    D.to_csv(os.path.join(out, "design_choices.tsv"), sep="\t", index=False, float_format="%.4f")
    R.to_csv(os.path.join(out, "person_risk.tsv"), sep="\t", index=False, float_format="%.4f")
    an.formula_scores.rename_axis("sample").to_csv(os.path.join(out, "person_pathway_scores.tsv"), sep="\t", float_format="%.4f")
    an.best_scores.rename_axis("sample").to_csv(os.path.join(out, "person_pathway_scores_best_formula.tsv"), sep="\t", float_format="%.4f")
    EC, const = an.ensemble_contrib
    EC = EC.copy()
    EC.index = c.samples
    EC.insert(0, "constant", const)
    EC.insert(0, "ensemble_risk_final_model", EC.sum(axis=1))
    EC.rename_axis("sample").to_csv(os.path.join(out, "person_ensemble_pathway_contributions.tsv"), sep="\t", float_format="%.5f")
    oof = pd.DataFrame({k: v for k, v in an.P.items()}, index=c.samples)
    oof.insert(0, "fold", an.folds)
    oof.insert(0, "outcome", c.y)
    oof.rename_axis("sample").to_csv(os.path.join(out, "predictions_out_of_fold.tsv"), sep="\t", float_format="%.5f")
    pd.DataFrame({"fold": range(len(an.choice)), "selected_configuration": an.choice}).to_csv(
        os.path.join(out, "selected_in_each_fold.tsv"), sep="\t", index=False)
    ew = pd.DataFrame(sorted(an.stack_w.items(), key=lambda x: -x[1]), columns=["configuration", "mean_weight_share"])
    ew.to_csv(os.path.join(out, "ensemble_weights.tsv"), sep="\t", index=False, float_format="%.4f")
    fm = an.final["formula"]
    coef = pd.DataFrame({"pathway": fm["pathways"], "coefficient": fm["coef"]}).sort_values("coefficient", key=np.abs, ascending=False)
    coef.to_csv(os.path.join(out, "formula_pathway_coefficients.tsv"), sep="\t", index=False, float_format="%.5f")
    bm = an.final["best_formula"]
    bcoef = pd.DataFrame({"pathway": bm["pathways"], "coefficient": bm["coef"]}).sort_values("coefficient", key=np.abs, ascending=False)
    bcoef.to_csv(os.path.join(out, "best_formula_pathway_coefficients.tsv"), sep="\t", index=False, float_format="%.5f")
    formula = dict(formula=an.formula, meaning=describe(an.formula), selected_in_folds=sum(1 for x in an.choice if x == an.formula),
                   best_formula_after_the_fact=an.best_after, best_formula_meaning=describe(an.best_after),
                   best_formula_metric=float(an.G[an.best_after]["metric"]),
                   note="The formula is the configuration selected most often inside the training folds, refitted on all samples. "
                        "The best formula was chosen after seeing the held-out results: its metric here is optimistic; test it on new data.")
    with open(os.path.join(out, "formula.json"), "w") as fh:
        json.dump(formula, fh, indent=1)
    figures(an, os.path.join(out, "figures"), perf, C, D, R)
    summary = dict(version=__version__, samples=len(c.y), kind=c.kind, case=c.case_label, mirna_keys=len(c.keys),
                   covariates=c.cnames, configurations=len(an.G), settings=getattr(an, "settings", {}),
                   performance={r.model: r.value for r in perf.itertuples()}, **info)
    if RS is not None:
        summary["performance_mean_over_repeats"] = {r.model: r.mean for r in RS[0].itertuples()}
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, default=float)
    write_report(an, out, perf, comp, C, D, R, formula, summary, RS)
    return summary


def describe(q):
    m, alpha, coll, w, M = parse_cid(q)
    return f"target map {m}, dilution {alpha:g}, gene sets {coll}, gene weight {w}, scoring {M}"


def write_report(an, out, perf, comp, C, D, R, formula, summary, RS=None):
    c = an.c
    lab = "AUC" if c.kind == "binary" else "Spearman rho"
    pv = perf.set_index("model")
    L = [f"# miRBurden report", "",
         f"miRBurden {__version__}. {len(c.y)} samples, {len(c.keys)} miRNA keys, outcome "
         + (f"binary ({int(c.y.sum())} cases, case = '{c.case_label}')" if c.kind == "binary" else "ordinal/continuous") + ". "
         f"{len(an.G)} configurations evaluated in {an.K}-fold cross-validation (preset '{an.preset}', seed {an.seed}). "
         "Every number below is an out-of-fold estimate: held-out samples were used only for the final prediction, "
         "except the best formula, which is an optimistic reference.", "",
         "## Performance" + (" (first fold split; all splits below)" if RS is not None else ""), "", f"| Model | {lab} (95% CI) |" + (" AUPRC | Balanced accuracy |" if c.kind == "binary" else ""),
         "|---|---|" + ("---|---|" if c.kind == "binary" else "")]
    for m in pv.index:
        r = pv.loc[m]
        L.append(f"| {m} | {_fmt(r.value)} ({_fmt(r.ci_low)} to {_fmt(r.ci_high)}) |"
                 + (f" {_fmt(r.auprc)} | {_fmt(r.balanced_accuracy)} |" if c.kind == "binary" else ""))
    L += ["", "Comparisons in the same folds" + (" (first fold split)" if RS is not None else "") + ":", "",
          "| Model | Reference | Difference (95% CI) | P |", "|---|---|---|---|"]
    for r in comp.itertuples():
        L.append(f"| {r.model} | {r.reference} | {r.diff:+.3f} ({r.low:+.3f} to {r.high:+.3f}) | {r.p:.3g} |")
    if an.hybrid_share:
        L += ["", "The hybrid stacks the same library of configurations together with miRNA ridge (and, with covariates, the clinical "
              f"model), so it can draw on miRNA-level signal that the pathway scores leave out. miRNA ridge received a median "
              f"{np.nanmedian(an.hybrid_share):.0%} of the hybrid's weight across training folds.", ""]
    if RS is not None:
        RSm, RC, forms = RS
        L += [f"### Over {int(RSm.repeats.max())} repeated cross-validations (different fold splits)", "",
              f"| Model | Mean {lab} | SD | Range |", "|---|---|---|---|"]
        for r in RSm.itertuples():
            L.append(f"| {r.model} | {_fmt(r.mean)} | {_fmt(r.std)} | {_fmt(r.min)} to {_fmt(r.max)} |")
        L += ["", "| Model | Reference | Mean difference | Range | Repeats better |", "|---|---|---|---|---|"]
        for r in RC.itertuples():
            L.append(f"| {r.model} | {r.reference} | {r.mean_difference:+.3f} | {r.min_difference:+.3f} to {r.max_difference:+.3f} | "
                     f"{r.repeats_better} of {r.repeats} |")
        L += ["", "Formula of each repeat: " + "; ".join(f"{f} ({forms.count(f)} of {len(forms)})" for f in sorted(set(forms), key=forms.index))
              + ". The model, the formula and "
              "the person-level tables come from the first cross-validation and the fit on all samples.", ""]
    L += ["", "![Performance](figures/performance.png)", "",
          "## The formula", "",
          f"Selected most often inside the training folds ({formula['selected_in_folds']} of {an.K}): **{formula['meaning']}**. "
          "Its pathway scores for every sample are in `person_pathway_scores.tsv` and its coefficients in "
          "`formula_pathway_coefficients.tsv`.", "",
          f"Best formula after the fact ({lab} {formula['best_formula_metric']:.3f}, optimistic): {formula['best_formula_meaning']}. "
          "Use it as a hypothesis to test on new data, not as a performance estimate. It is refitted on all samples and kept in "
          "`model.pkl`, so `mirburden score` applies it to an independent cohort; its pathway scores are in "
          "`person_pathway_scores_best_formula.tsv` and its coefficients in `best_formula_pathway_coefficients.tsv`.", "",
          "## The ensemble, pathway by pathway", "",
          "Every ensemble member is a ridge model on pathway scores, so the ensemble risk is an exact sum of pathway terms. "
          "`person_ensemble_pathway_contributions.tsv` gives, for every sample, each pathway's contribution to the final model's "
          "risk (summed over the members that use it), the constant, and their total; pathways are ordered by mean absolute contribution.", "",
          "## The configuration landscape", "",
          f"{int(C.beats_mirna_ridge.sum())} of {len(C)} configurations beat miRNA ridge out of fold. "
          "All configurations are in `configurations.tsv`; the paired effect of each design choice is in `design_choices.tsv`.", "",
          "![Landscape](figures/configuration_landscape.png)", ""]
    if os.path.exists(os.path.join(out, "figures", "design_choices.png")):
        L += ["![Design choices](figures/design_choices.png)", ""]
    L += ["## Person-level output", "",
          f"`person_risk.tsv` gives each sample's out-of-fold risk ({R.attrs.get('risk_model', '')}), its risk quintile and the three "
          "pathways of the formula that raise its predicted risk most.", "", "![Risk quintiles](figures/risk_quintiles.png)", "",
          "## Scoring new samples", "", "```", "mirburden score --model " + os.path.join(out, "model.pkl") + " --mirna NEW_MATRIX.csv --out NEW_DIR", "```", "",
          "Pathway inference: an association between a pathway score and the outcome is, by itself, no evidence that the miRNAs act on "
          "that pathway (see the paper, Results: pathway inference from miRNA targets is largely non-specific).", ""]
    st = summary.get("settings", {})
    pp = st.get("preprocessing", {})
    if st:
        L += ["## Settings of this run", "",
              f"- Input values: {pp.get('scale')}; normalization: {pp.get('normalize')}"
              + (" (raw counts were detected)" if pp.get("raw_counts_detected") and pp.get("normalize") == "none" else "")
              + f"; expression filter: " + (f">= {pp.get('min_expression'):g} in >= {pp.get('min_samples'):.0%} of samples"
                                             if pp.get("min_expression") is not None else "none")
              + f"; miRNAs missing in more than {pp.get('max_missing', 0.2):.0%} of samples dropped; {pp.get('keys')} miRNA keys used",
              f"- Scope: preset {st.get('preset')}; target maps {', '.join(st.get('maps', []))}; dilutions "
              f"{', '.join(f'{x:g}' for x in st.get('dilutions', []))}; collections {', '.join(st.get('collections', []))}; "
              f"gene weights {', '.join(st.get('weights', []))}; scoring rules {', '.join(st.get('scoring', []))}",
              f"- Validation: {st.get('folds')}-fold cross-validation, {st.get('repeats')} repeat(s), seed {st.get('seed')}; "
              f"ensemble of the {st.get('top_library')} best configurations",
              f"- Covariates: {', '.join(st.get('covariates') or []) or 'none'}",
              f"- Run time {summary.get('minutes')} min; miRBurden {__version__}", ""]
    with open(os.path.join(out, "REPORT.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
