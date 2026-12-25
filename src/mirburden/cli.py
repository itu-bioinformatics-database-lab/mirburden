"""Command line: mirburden demo | fetch-resources | check | profile | run | score."""
from __future__ import annotations

import argparse
import datetime as _dt
import os
import platform
import sys
import time

import numpy as np
import pandas as pd

from . import __version__


class Log:
    def __init__(self, path=None):
        self.fh = open(path, "a") if path else None
        self.t0 = time.time()

    def __call__(self, msg):
        line = f"[{time.strftime('%H:%M:%S')} +{time.time() - self.t0:6.1f}s] {msg}"
        print(line, flush=True)
        if self.fh:
            self.fh.write(line + "\n")
            self.fh.flush()


def _workers(v):
    n = os.cpu_count() or 1
    return max(1, n - 1) if v in (None, 0) else int(v)


def add_data_args(p, outcome=True, outcome_required=True):
    g = p.add_argument_group("your data")
    g.add_argument("--mirna", required=True, help="miRNA matrix (csv, tsv, txt, xlsx or parquet; may be gzipped): samples x miRNAs "
                   "or miRNAs x samples; miRNA names or miRBase accessions (MIMAT...)")
    g.add_argument("--scale", choices=["auto", "abundance", "log2"], default="auto",
                   help="how the values are given: abundance (counts, CPM, intensities) or log2 values; auto (default) "
                        "detects it and says what it found")
    g.add_argument("--orientation", choices=["auto", "samples-in-rows", "samples-in-columns"], default="auto")
    g.add_argument("--covariates", help="optional clinical covariates (first column: sample ID)")
    g.add_argument("--covariate-columns", nargs="+", help="covariate columns to use (default: all)")
    g.add_argument("--sample-column", help="sample ID column of the outcome and covariate files (default: first column)")
    if outcome:
        g.add_argument("--outcome", required=outcome_required, help="outcome file (first column: sample ID)"
                       + ("" if outcome_required else "; without it, check tests the miRNA matrix and resources for 'profile'"))
        g.add_argument("--outcome-column", help="outcome column (default: the first other column)")
        g.add_argument("--case", help="value of the case group for a binary outcome (default: guessed, e.g. 1, case, yes)")
        g.add_argument("--group-column", help="person ID column when a person has several samples (kept in one fold)")
        add_preprocessing_args(p)


def add_resource_args(p):
    g = p.add_argument_group("resources and scope")
    g.add_argument("--resources", required=True, help="resources folder with targets/, genesets/ and weights/ (see README)")
    g.add_argument("--maps", nargs="+", help="target maps to use (default: all found; names as printed by check)")
    g.add_argument("--collections", nargs="+", help="gene-set collections to use (default: all found)")
    g.add_argument("--weights", nargs="+", help="gene weights to use (default: all found; UNIFORM is always available)")
    g.add_argument("--no-evidence-maps", action="store_true", help="do not build single-method miRTarBase maps")
    g.add_argument("--preset", default="standard", choices=["quick", "standard", "thorough", "fast", "full"],
                   help="quick: 2 dilutions x 3 scoring rules, 1 cross-validation; standard (default): the paper's space, "
                        "3 dilutions x 5 scoring rules, 1 cross-validation; thorough: the paper's space, cross-validation "
                        "repeated on 5 fold splits")
    g.add_argument("--dilutions", nargs="+", type=float, help="override the preset's dilutions (0 to 1; paper: 0 0.5 1)")
    g.add_argument("--scoring", nargs="+", type=str.upper, help="override the preset's scoring rules (SUM LOGSUM ZSUM ZIDF PLAGE)")
    g.add_argument("--folds", type=int, default=10, help="cross-validation folds (default 10, as in the paper)")
    g.add_argument("--repeats", type=int, help="repeated cross-validations on different fold splits (default: from the preset)")
    g.add_argument("--top-library", type=int, default=200, help="configurations stacked in the ensemble (default 200, as in the paper)")
    g.add_argument("--seed", type=int, default=1, help="seed of the fold split (repeat r uses seed + r)")
    g.add_argument("--workers", type=int, default=0, help="parallel processes (default: all cores but one)")


def add_preprocessing_args(p):
    q = p.add_argument_group("preprocessing (nothing is applied unless you ask for it)")
    q.add_argument("--normalize", choices=["none", "cpm", "auto"], default="none",
                   help="none (default): values used as given; cpm: counts per million of the reads on miRNAs, sample "
                        "by sample (for raw small RNA-seq counts); auto: cpm only if the values are raw counts")
    q.add_argument("--min-expression", type=float, default=None,
                   help="keep miRNAs whose value (after normalization, linear scale) is at least this in at least "
                        "--min-samples of the samples (default: no filter)")
    q.add_argument("--min-samples", type=float, default=0.1, help="fraction of samples for --min-expression (default 0.1)")
    q.add_argument("--max-missing", type=float, default=0.2,
                   help="drop miRNAs missing in more than this fraction of samples (default 0.2); other missing values "
                        "are set to half the miRNA's smallest positive value")


def add_profile_args(p):
    g = p.add_argument_group("your data")
    g.add_argument("--mirna", required=True, help="miRNA matrix (csv, tsv, txt, xlsx or parquet; may be gzipped): samples x "
                   "miRNAs or miRNAs x samples; miRNA names or miRBase accessions (MIMAT...). The only file you need")
    g.add_argument("--scale", choices=["auto", "abundance", "log2"], default="auto",
                   help="how the values are given (default: detected, and reported)")
    g.add_argument("--orientation", choices=["auto", "samples-in-rows", "samples-in-columns"], default="auto")
    add_preprocessing_args(p)
    c = p.add_argument_group("configuration of the scores (default: the paper's design rules)")
    c.add_argument("--resources", required=True, help="resources folder with targets/, genesets/ and weights/ (see README)")
    c.add_argument("--maps", nargs="+", help="target map(s), or 'all' (default: the consensus of miRTarBase and TarBase if "
                   "present, otherwise the best available)")
    c.add_argument("--dilutions", nargs="+", help="dilution(s) between 0 and 1, or 'all' = 0 0.5 1 (default: 1)")
    c.add_argument("--collections", nargs="+", help="gene-set collection(s), or 'all' (default: GOBP if present)")
    c.add_argument("--weights", nargs="+", help="gene weight(s), or 'all' (default: UNIFORM)")
    c.add_argument("--platform", choices=["array", "sequencing"], default="array",
                   help="chooses the default scoring rule as in the paper: array -> SUM (default), sequencing -> LOGSUM")
    c.add_argument("--scoring", nargs="+", type=str.upper, help="scoring rule(s) (SUM LOGSUM ZSUM ZIDF PLAGE), or 'all'; overrides --platform")
    c.add_argument("--all-configurations", action="store_true", help="every combination of the target maps, dilutions "
                   "(0, 0.5, 1), collections, gene weights and scoring rules in the resources (same as 'all' for each option)")
    c.add_argument("--configuration", nargs="+", help="configuration ID(s) as written by 'mirburden run' (formula.json), "
                   "e.g. 'msigdb_mirdb@1|GOMF|UNIFORM|LOGSUM'; overrides the options above")
    c.add_argument("--no-evidence-maps", action="store_true", help="do not build single-method miRTarBase maps")
    r = p.add_argument_group("reference for standardization (default: all samples)")
    r.add_argument("--reference", help="COLUMN=VALUE of the annotation file, e.g. diagnosis=control: scores are then "
                   "relative to these samples")
    r.add_argument("--reference-samples", help="file with the IDs of the reference samples (one per line)")
    x = p.add_argument_group("optional analyses (each runs only when asked for)")
    x.add_argument("--annotation", help="table with sample information (first column: sample ID), needed by the analyses below")
    x.add_argument("--sample-column", help="sample ID column of the annotation file (default: first column)")
    x.add_argument("--compare", help="annotation column with groups: compare pathway burden between groups")
    x.add_argument("--compare-order", nargs="+", help="order of the groups (the first is the baseline of differences)")
    x.add_argument("--correlate", nargs="+", help="annotation column(s) with numeric traits: correlate pathway burden with them")
    x.add_argument("--adjust-for", nargs="+", help="annotation column(s) used as covariates in --compare and --correlate")
    x.add_argument("--clusters", help="'auto' or a number: group samples by their pathway profile (k-means)")
    x.add_argument("--rewired", type=int, default=0, help="N: test each association against N degree-preserving rewired "
                   "target maps (specificity, as in the paper; 100 is a good number)")
    x.add_argument("--top", type=int, default=10, help="pathways listed per sample in person_top_pathways.tsv (default 10)")
    x.add_argument("--no-figures", action="store_true")
    x.add_argument("--figures-all", action="store_true", help="draw figures for every configuration (default: the first 5)")
    x.add_argument("--compress", action="store_true", help="gzip the score tables (automatic with more than 5 configurations)")


def cmd_profile(a):
    from .profile import run_profile
    os.makedirs(a.out, exist_ok=True)
    log = Log(os.path.join(a.out, "profile_log.txt"))
    log(f"miRBurden {__version__} profile | Python {platform.python_version()} | {_dt.datetime.now().isoformat(timespec='seconds')}")
    log("command: " + " ".join(sys.argv))
    if a.clusters and a.clusters != "auto":
        try:
            if int(a.clusters) < 2:
                raise ValueError
        except ValueError:
            raise SystemExit("--clusters must be 'auto' or a number of at least 2")
    return run_profile(a, log)


def _assemble(a, log):
    from .data import assemble
    return assemble(a.mirna, a.outcome, a.outcome_column, a.case, a.covariates, a.covariate_columns, a.sample_column,
                    a.group_column, a.scale, a.orientation, log=log, normalize=a.normalize,
                    min_expression=a.min_expression, min_samples=a.min_samples, max_missing=a.max_missing)


def _analysis(a, c, r, log, seed):
    from .engine import Analysis
    return Analysis(c, r, preset=a.preset, seed=seed, workers=_workers(a.workers), top_library=a.top_library, log=log,
                    folds=a.folds, dilutions=a.dilutions, methods=a.scoring)


def _repeats(a):
    from .engine import preset_of
    n = a.repeats if a.repeats else preset_of(a.preset)[1]["repeats"]
    if n < 1:
        raise SystemExit("--repeats must be at least 1")
    return int(n)


def cmd_run(a, log=None):
    from .model import save_model
    from .report import performance_table, comparison_table, write_all
    from .resources import load_resources
    os.makedirs(a.out, exist_ok=True)
    log = log or Log(os.path.join(a.out, "run_log.txt"))
    log(f"miRBurden {__version__} | Python {platform.python_version()} | {_dt.datetime.now().isoformat(timespec='seconds')}")
    log("command: " + " ".join(sys.argv))
    c = _assemble(a, log)
    r = load_resources(a.resources, a.maps, a.collections, a.weights, evidence_maps=not a.no_evidence_maps, log=log)
    t0 = time.time()
    R = _repeats(a)
    an = _analysis(a, c, r, log, a.seed)
    log(f"scope: preset '{an.preset}', {len(an.maps)} target maps, dilutions {', '.join(f'{x:g}' for x in an.alphas)}, "
        f"{len(an.colls)} collections, {len(r.weights)} gene weights, scoring {', '.join(an.methods)}, {an.K} folds, "
        f"{R} cross-validation(s), ensemble of the {an.top} best configurations")
    reps = []
    for i in range(R):
        ai = an if i == 0 else _analysis(a, c, r, log, a.seed + i)
        if R > 1:
            log(f"cross-validation {i + 1} of {R} (seed {a.seed + i})")
        ai.run_grid()
        ai.run_algorithm()
        reps.append(dict(repeat=i + 1, seed=a.seed + i, performance=performance_table(ai), comparisons=comparison_table(ai),
                         formula=ai.formula))
        if i > 0:
            del ai
    an.fit_final()
    an.settings = dict(preset=an.preset, maps=list(an.maps), dilutions=list(an.alphas), collections=list(an.colls),
                       weights=list(r.weights), scoring=list(an.methods), folds=an.K, repeats=R, seed=a.seed,
                       top_library=an.top, workers=an.workers, preprocessing=c.preprocessing,
                       covariates=c.cnames, mirna=os.path.abspath(a.mirna), outcome=os.path.abspath(a.outcome),
                       resources=os.path.abspath(a.resources))
    save_model(os.path.join(a.out, "model.pkl"), an)
    if getattr(a, "save_scores", "formulas") != "formulas":
        save_configuration_scores(an, c, r, a.out, a.save_scores, log)
    s = write_all(an, a.out, dict(minutes=round((time.time() - t0) / 60, 2)), repeats=reps)
    print_summary(an, s, reps, a.out, log)
    return an


def save_configuration_scores(an, c, r, out, which, log):
    """Every sample's pathway scores under each ensemble member ('members') or each evaluated configuration ('all'),
    fitted on all samples as in the final model."""
    from .profile import Profile, slug
    if which == "members":
        w = {m["cid"]: m["weight"] for m in an.final["ensemble"]["members"]}
        cids = sorted(w, key=lambda q: -w[q])
    else:
        cids = sorted(an.G, key=lambda q: -an.G[q]["metric"] if np.isfinite(an.G[q]["metric"]) else 9)
    d = os.path.join(out, "scores")
    os.makedirs(d, exist_ok=True)
    prof = Profile(c.samples, c.keys, c.X, c.canon, r, log=log)
    rows = []
    for i, q in enumerate(cids, 1):
        try:
            S = prof.scores(q)["scores"]
        except SystemExit as e:
            log(f"  {q}: not saved ({e})")
            continue
        f = slug(q) + ".tsv.gz"
        S.rename_axis("sample").to_csv(os.path.join(d, f), sep="\t", float_format="%.4f")
        g = an.G.get(q, {})
        rows.append(dict(configuration=q, file=f, pathways=S.shape[1], out_of_fold_metric=g.get("metric", np.nan),
                         ensemble_weight=next((m["weight"] for m in an.final["ensemble"]["members"] if m["cid"] == q), 0.0)))
        if i % max(1, len(cids) // 5) == 0:
            log(f"  pathway scores saved for {i}/{len(cids)} configurations")
    pd.DataFrame(rows).to_csv(os.path.join(d, "index.tsv"), sep="\t", index=False, float_format="%.4f")
    log(f"pathway scores of {len(rows)} configurations ({which}) in {d}")


def print_summary(an, s, reps, out, log):
    c = an.c
    lab = "AUC" if c.kind == "binary" else "Spearman rho"
    P = reps[0]["performance"].set_index("model")
    lines = ["", "=" * 78, f"miRBurden results: {len(c.y)} samples, out-of-fold {lab} ({an.K}-fold cross-validation"
             + (f", mean of {len(reps)} repeats" if len(reps) > 1 else "") + ")", "-" * 78]
    allp = pd.concat([x["performance"].assign(repeat=x["repeat"]) for x in reps])
    for m in P.index:
        v = allp[allp.model == m].value
        tag = "  (optimistic: chosen after the fact)" if "after the fact" in m else ""
        rng = f"  range {v.min():.3f}-{v.max():.3f}" if len(reps) > 1 else f"  95% CI {P.loc[m, 'ci_low']:.3f}-{P.loc[m, 'ci_high']:.3f}"
        lines.append(f"  {m:<52s} {v.mean():.3f}{rng}{tag}")
    comp = reps[0]["comparisons"]
    lines.append("-" * 78)
    keep = [r for r in comp.itertuples() if r.reference in ("miRNA ridge", "miRNA ridge + covariates") and "selected" not in r.model]
    if len(reps) == 1:
        lines.append("  paired comparisons in the same folds (difference, 95% CI, DeLong P):")
        for row in keep:
            lines.append(f"  {row.model} vs {row.reference}: {row.diff:+.3f} ({row.low:+.3f} to {row.high:+.3f}), P = {row.p:.2g}")
    else:
        from .report import repeats_tables
        RC = repeats_tables(reps)[2].set_index(["model", "reference"])
        lines.append(f"  paired comparisons over {len(reps)} fold splits (mean difference, range, splits in which the model was better):")
        for row in keep:
            r = RC.loc[(row.model, row.reference)]
            lines.append(f"  {row.model} vs {row.reference}: {r.mean_difference:+.3f} ({r.min_difference:+.3f} to "
                         f"{r.max_difference:+.3f}), better in {int(r.repeats_better)} of {int(r.repeats)}")
    lines += ["-" * 78, f"  formula (selected most often in the training folds): {an.formula}",
              f"  best formula (after the fact; test it on new data): {an.best_after}", "-" * 78,
              f"  REPORT.md                 the full report with figures",
              f"  person_risk.tsv           each sample's out-of-fold risk, quintile and top pathways",
              f"  person_pathway_scores*.tsv, person_ensemble_pathway_contributions.tsv   pathway scores per sample",
              f"  model.pkl                 apply to new samples: mirburden score --model {os.path.join(out, 'model.pkl')} ...",
              f"  all files in {out}", "=" * 78]
    for ln in lines:
        log(ln)


def cmd_score(a):
    from .model import score_new
    os.makedirs(a.out, exist_ok=True)
    log = Log(os.path.join(a.out, "score_log.txt"))
    P, S, T, info = score_new(a.model, a.mirna, a.covariates, a.sample_column, a.scale, a.orientation, log)
    P.to_csv(os.path.join(a.out, "predictions.tsv"), sep="\t", float_format="%.5f")
    S.to_csv(os.path.join(a.out, "pathway_scores.tsv"), sep="\t", float_format="%.4f")
    T.to_csv(os.path.join(a.out, "top_pathways.tsv"), sep="\t")
    files = ["predictions.tsv", "pathway_scores.tsv", "top_pathways.tsv"]
    if "best_scores" in info:
        info["best_scores"].to_csv(os.path.join(a.out, "pathway_scores_best_formula.tsv"), sep="\t", float_format="%.4f")
        files.append("pathway_scores_best_formula.tsv")
    D = info["ensemble_contrib"].copy()
    D.insert(0, "constant", info["ensemble_constant"])
    D.insert(0, "ensemble_risk", D.sum(axis=1))
    D.to_csv(os.path.join(a.out, "ensemble_pathway_contributions.tsv"), sep="\t", float_format="%.5f")
    files.append("ensemble_pathway_contributions.tsv")
    log(f"scored {len(P)} samples in {a.out}: " + ", ".join(files))
    return P


def cmd_check(a):
    from .resources import load_resources
    log = Log()
    if not a.outcome:
        from .data import read_mirna
        from .profile import default_collection, default_map
        from .data import target_matrix
        K, canon = read_mirna(a.mirna, scale=a.scale, orientation=a.orientation, log=log, normalize=a.normalize,
                              min_expression=a.min_expression, min_samples=a.min_samples, max_missing=a.max_missing)
        r = load_resources(a.resources, a.maps, a.collections, a.weights, evidence_maps=not a.no_evidence_maps, log=log)
        for nm, pairs in r.maps.items():
            A = target_matrix(pairs, canon, list(K.columns), r.genes)
            log(f"  {nm}: {int((np.diff(A.indptr) > 0).sum())} of {K.shape[1]} miRNA keys have targets")
        log(f"default configuration of 'profile': map {default_map(list(r.maps))}, dilution 1, collection "
            f"{default_collection(list(r.collections))}, weight UNIFORM, scoring SUM (array) or LOGSUM (--platform sequencing)")
        log("inputs look usable for 'mirburden profile' (add --outcome to check them for 'mirburden run')")
        return
    c = _assemble(a, log)
    r = load_resources(a.resources, a.maps, a.collections, a.weights, evidence_maps=not a.no_evidence_maps, log=log)
    an = _analysis(a, c, r, log, a.seed)
    R = _repeats(a)
    n_cfg = len(an.jobs) * len(r.weights) * len(an.methods)
    log(f"scope: preset '{an.preset}': {len(an.maps)} target maps x {len(an.alphas)} dilutions x {len(an.colls)} collections x "
        f"{len(r.weights)} gene weights x {len(an.methods)} scoring rules = up to {n_cfg} configurations, each fitted in "
        f"{an.K} folds + on all samples, {R} cross-validation(s)")
    if not a.no_estimate:
        log("timing a sample of the work to estimate the run time ...")
        est = an.estimate_minutes() * R
        log(f"estimated run time: about {est:.0f} min with {an.workers} worker(s) "
            f"({est * an.workers:.0f} min of one core; the estimate can be off by a factor of 2)")
    log("inputs look usable")


def cmd_demo(a):
    from .demo import make_demo
    out = a.out
    p = make_demo(out, n=a.samples)
    log = Log(os.path.join(out, "demo_log.txt"))
    log(f"demo data and resources written to {out}")
    ns = argparse.Namespace(mirna=p["mirna"], outcome=p["outcome"], outcome_column="diagnosis", case="case", covariates=p["covariates"],
                            covariate_columns=None, sample_column=None, group_column=None, scale="abundance", orientation="auto",
                            normalize="none", min_expression=None, min_samples=0.1, max_missing=0.2,
                            resources=p["resources"], maps=None, collections=None, weights=None, no_evidence_maps=False,
                            out=os.path.join(out, "results"), preset=a.preset, seed=1, workers=a.workers, top_library=200,
                            dilutions=None, scoring=None, folds=10, repeats=None)
    cmd_run(ns, log)
    sc = argparse.Namespace(model=os.path.join(out, "results", "model.pkl"), mirna=p["new_mirna"], covariates=None, sample_column=None,
                            scale="abundance", orientation="auto", out=os.path.join(out, "new_samples_scored"))
    cmd_score(sc)
    log("the same miRNA matrix without the outcome: pathway burden profile with the configuration that generated the "
        "synthetic signal (standardized log levels, no dilution), a group comparison, clusters and a specificity check")
    main(["profile", "--mirna", p["mirna"], "--scale", "abundance", "--resources", p["resources"], "--out",
          os.path.join(out, "profile"), "--maps", "demo_experimental", "--dilutions", "0", "--scoring", "ZSUM",
          "--annotation", p["outcome"], "--compare", "diagnosis", "--compare-order", "control", "case",
          "--clusters", "auto", "--rewired", "20"])
    log(f"open {os.path.join(out, 'results', 'REPORT.md')} (prediction with the outcome) and "
        f"{os.path.join(out, 'profile', 'REPORT.md')} (profile without it)")


def cmd_fetch(a):
    from .resources import fetch_resources
    ok = fetch_resources(a.dir, collections=a.collections, targetscan=not a.no_targetscan, gnomad=not a.no_gnomad)
    bad = [k for k, v in ok.items() if not v]
    has_map = any(v for k, v in ok.items() if k.endswith((".gmt", ".zip")) and not k.startswith("miR_Family"))
    has_sets = any(v for k, v in ok.items() if k.upper() in [c.upper() for c in a.collections])
    print(f"resources in {a.dir}: " + ("all downloaded" if not bad else f"not downloaded: {', '.join(bad)} (see the messages above)"))
    print("Optional: add miRTarBase / TarBase tables to targets/ and CRISPR screens to weights/screens/ (README: Resources).")
    if not has_map or not has_sets:
        print("miRBurden needs at least one target map and one gene-set collection: add the missing files by hand (README: Resources).")
        return 1
    print(f"Ready: mirburden check --mirna ... --outcome ... --resources {a.dir}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mirburden", description="miRBurden: personalized microRNA pathway burden scoring",
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="Only a miRNA matrix:  mirburden profile --mirna M.csv --resources R --out OUT\n"
                                        "With an outcome:      mirburden run --mirna M.csv --outcome O.csv --resources R --out OUT\n"
                                        "New samples:          mirburden score --model OUT/model.pkl --mirna NEW.csv --out NEW\n"
                                        "Every command: mirburden COMMAND --help")
    ap.add_argument("--version", action="version", version=f"miRBurden {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="run the whole method on a synthetic cohort (about a minute)")
    d.add_argument("--out", default="mirburden_demo", help="output folder (default: mirburden_demo)")
    d.add_argument("--samples", type=int, default=300, help="samples in the synthetic cohort (default: 300)")
    d.add_argument("--preset", default="standard", choices=["quick", "standard", "thorough", "fast", "full"],
                   help="scope of the demo run (default: standard)")
    d.add_argument("--workers", type=int, default=0, help="parallel processes (default: all cores but one)")
    f = sub.add_parser("fetch-resources", help="download miRDB and TargetScan targets, GO/KEGG gene sets and gnomAD constraint")
    f.add_argument("--dir", default="mirburden_resources", help="resources folder to create or complete (default: mirburden_resources)")
    f.add_argument("--collections", nargs="+", default=["GOBP", "GOMF", "GOCC", "KEGG"],
                   help="GOBP GOMF GOCC KEGG (the paper's default); REACTOME and HALLMARK can be added")
    f.add_argument("--no-targetscan", action="store_true", help="do not download TargetScan predictions")
    f.add_argument("--no-gnomad", action="store_true", help="do not download gnomAD constraint (no CONSTRAINT gene weight)")
    c = sub.add_parser("check", help="check your files and resources before 'profile' or 'run' (with a run-time estimate)")
    add_data_args(c, outcome_required=False)
    add_resource_args(c)
    c.add_argument("--no-estimate", action="store_true", help="skip the run-time estimate")
    pr = sub.add_parser("profile", help="pathway burden scores for every sample from the miRNA matrix alone (no outcome), "
                        "with optional group, trait, cluster and specificity analyses")
    add_profile_args(pr)
    pr.add_argument("--out", required=True, help="output folder")
    r = sub.add_parser("run", help="with an outcome: learn how to score pathways for it, honest accuracy, and a model")
    add_data_args(r)
    add_resource_args(r)
    r.add_argument("--out", required=True, help="output folder")
    r.add_argument("--save-scores", choices=["formulas", "members", "all"], default="formulas",
                   help="per-sample pathway scores to save: formulas (default: the selected and the best formula), "
                        "members (also every configuration in the final ensemble), all (also every configuration evaluated)")
    s = sub.add_parser("score", help="score new samples with a fitted model")
    s.add_argument("--model", required=True, help="model.pkl written by 'mirburden run'")
    add_data_args(s, outcome=False)
    s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    pd.set_option("display.width", 160)
    try:
        return _dispatch(a)
    except FileNotFoundError as e:
        raise SystemExit(f"file not found: {e.filename}")
    except PermissionError as e:
        raise SystemExit(f"cannot read or write {e.filename}: permission denied")
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as e:
        raise SystemExit(f"could not read a table: {e}")


def _dispatch(a):
    if a.cmd == "profile":
        cmd_profile(a)
    elif a.cmd == "run":
        cmd_run(a)
    elif a.cmd == "score":
        cmd_score(a)
    elif a.cmd == "check":
        cmd_check(a)
    elif a.cmd == "demo":
        cmd_demo(a)
    elif a.cmd == "fetch-resources":
        return cmd_fetch(a)
    return 0
