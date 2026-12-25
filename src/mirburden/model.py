"""The fitted miRBurden model: save, load and score new samples."""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

from . import __version__
from .data import read_covariates, read_mirna
from . import core
from .engine import HYBRID, HYBRID_C, apply_features, ensemble_contributions
from .names import key_of, stems_of


def save_model(path, analysis):
    c = analysis.c
    obj = dict(version=__version__, keys=c.keys, canon=c.canon, x_median=np.median(c.X, axis=0), kind=c.kind,
               case_label=c.case_label, covariates=c.cnames, final=analysis.final, formula_id=analysis.formula,
               normalization=getattr(c, "normalization", "none"), preprocessing=getattr(c, "preprocessing", {}),
               settings=getattr(analysis, "settings", {}),
               n_train=len(c.y), y_train_mean=float(np.mean(c.y)))
    with open(path, "wb") as fh:
        pickle.dump(obj, fh, protocol=4)


def load_model(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def align_new(model, mirna_path, scale="auto", orientation="auto", log=print):
    """New samples on the training miRNA keys (features summed per key; keys not measured get the training median)."""
    norm = model.get("normalization", "none")
    D, _ = read_mirna(mirna_path, scale=scale, orientation=orientation, max_missing=1.0, log=log, normalize=norm)
    keys, canon = model["keys"], model["canon"]
    cols = {}
    for f in D.columns:
        st = stems_of(f)
        k = canon.get(st[0], st[0]) if st else None
        if k is None:
            k = key_of(f, canon)
        cols.setdefault(k, []).append(f)
    X = np.empty((D.shape[0], len(keys)))
    found = 0
    for j, k in enumerate(keys):
        if k in cols:
            X[:, j] = D[cols[k]].sum(axis=1).values
            found += 1
        else:
            X[:, j] = model["x_median"][j]
    frac = found / len(keys)
    log(f"new samples: {D.shape[0]}; {found} of the {len(keys)} training miRNA keys measured ({frac:.0%})")
    if frac < 0.7:
        log("WARNING: fewer than 70% of the training miRNAs are measured in the new data; predictions may be unreliable "
            "(the platform or the miRNA names may differ)")
    return list(D.index), X, frac


def member_predict(mm, X, L):
    P = mm["parts"]
    F = apply_features(mm["M"], P, mm["par"], X, L)
    return mm["intercept"] + F @ mm["coef"], F


def _clinical_predict(cl, C):
    Cf = np.where(np.isnan(C), cl["par"]["med"], C)
    Cz = (Cf - cl["par"]["mu"]) / cl["par"]["sd"]
    return cl["intercept"] + Cz @ cl["coef"]


def _stack_predict(st, X, L, C=None):
    """Prediction of a stacked model: y_mean + sum of weight x (member prediction - its mean LOO prediction)."""
    p = st["y_mean"] + sum(m["weight"] * (member_predict(m, X, L)[0] - m["loo_mean"]) for m in st["members"])
    if "mirna" in st:
        r = st["mirna"]
        p = p + r["weight"] * (r["intercept"] + core.apply_z(L, r["zL"]) @ r["coef"] - r["loo_mean"])
    if "clinical" in st:
        cl = st["clinical"]
        p = p + cl["weight"] * (_clinical_predict(cl, C) - cl["loo_mean"])
    return p


def predict(model, X, C=None):
    L = np.log2(X + 1.0)
    out = {}
    ens = model["final"]["ensemble"]
    out["miRBurden ensemble"] = ens["y_mean"] + sum(m["weight"] * (member_predict(m, X, L)[0] - m["loo_mean"]) for m in ens["members"])
    fm = model["final"]["formula"]
    pf, F = member_predict(fm, X, L)
    out["miRBurden formula"] = pf
    extra = {}
    if "best_formula" in model["final"]:
        bm = model["final"]["best_formula"]
        pb, FB = member_predict(bm, X, L)
        out["miRBurden best formula"] = pb
        extra["best_scores"] = FB
    extra["ensemble_contrib"] = ensemble_contributions(ens, X, L)
    if "hybrid" in model["final"]:
        out[HYBRID] = _stack_predict(model["final"]["hybrid"], X, L)
    if C is not None and "ensemble_covariates" in model["final"]:
        out["miRBurden ensemble + covariates"] = _stack_predict(model["final"]["ensemble_covariates"], X, L, C)
        if "hybrid_covariates" in model["final"]:
            out[HYBRID_C] = _stack_predict(model["final"]["hybrid_covariates"], X, L, C)
    contrib = F * fm["coef"][None, :]
    return out, F, contrib, extra


def score_new(model_path, mirna_path, covariates_path=None, sample_col=None, scale="auto", orientation="auto", log=print):
    model = load_model(model_path)
    samples, X, frac = align_new(model, mirna_path, scale, orientation, log)
    C = None
    if covariates_path and model["covariates"]:
        Cd = read_covariates(covariates_path, sample_col).reindex(samples)
        missing = [c for c in model["covariates"] if c not in Cd.columns]
        if missing:
            log(f"covariates {missing} are missing in the new file; the model with covariates is not used")
        else:
            C = Cd[model["covariates"]].values.astype(float)
    preds, F, contrib, extra = predict(model, X, C)
    fm = model["final"]["formula"]
    P = pd.DataFrame(preds, index=samples)
    P.index.name = "sample"
    scores = pd.DataFrame(F, index=samples, columns=fm["pathways"])
    scores.index.name = "sample"
    top = []
    for i, s in enumerate(samples):
        o = np.argsort(-contrib[i])[:3]
        top.append({"sample": s, **{f"pathway_{j + 1}": fm["pathways"][o[j]] for j in range(min(3, len(o)))}})
    info = dict(fraction_keys_measured=frac, model=model)
    if "best_scores" in extra:
        bm = model["final"]["best_formula"]
        info["best_scores"] = pd.DataFrame(extra["best_scores"], index=samples, columns=bm["pathways"]).rename_axis("sample")
    D, const = extra["ensemble_contrib"]
    D.index = samples
    info["ensemble_contrib"] = D.rename_axis("sample")
    info["ensemble_constant"] = const
    return P, scores, pd.DataFrame(top).set_index("sample"), info
