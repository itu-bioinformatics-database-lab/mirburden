"""Performance metrics and paired tests (as in the paper)."""
from __future__ import annotations

import numpy as np
from scipy import stats


def auc(y, p):
    y = np.asarray(y)
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    y, p = y[ok], p[ok]
    n1 = int((y == 1).sum())
    n0 = len(y) - n1
    if n1 < 1 or n0 < 1:
        return np.nan
    r = stats.rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def spearman(y, p):
    ok = np.isfinite(p)
    if ok.sum() < 6:
        return np.nan
    return float(stats.spearmanr(np.asarray(p)[ok], np.asarray(y)[ok])[0])


def metric(y, p, kind):
    """AUC for binary outcomes; Spearman correlation for ordinal or continuous outcomes."""
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    if ok.sum() < 6 or (kind == "binary" and len(np.unique(np.asarray(y)[ok])) < 2):
        return np.nan
    return auc(np.asarray(y)[ok], p[ok]) if kind == "binary" else spearman(np.asarray(y)[ok], p[ok])


def on_auc_scale(value, kind):
    return value if kind == "binary" else (1 + value) / 2


def delong_components(y, P):
    pos, neg = P[:, y == 1], P[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    V10, V01, a = [], [], []
    for k in range(P.shape[0]):
        tx, ty = stats.rankdata(pos[k]), stats.rankdata(neg[k])
        tz = stats.rankdata(np.concatenate([pos[k], neg[k]]))
        V10.append((tz[:m] - tx) / n)
        V01.append(1.0 - (tz[m:] - ty) / m)
        a.append((tz[:m].sum() / m - (m + 1) / 2) / n)
    V10, V01 = np.array(V10), np.array(V01)
    S = np.atleast_2d(np.cov(V10) / m + np.cov(V01) / n)
    return np.array(a), S


def auc_ci(y, p, level=0.95):
    ok = np.isfinite(p)
    y_, p_ = np.asarray(y)[ok].astype(int), np.asarray(p, float)[ok]
    if len(np.unique(y_)) < 2:
        return np.nan, np.nan, np.nan
    a, S = delong_components(y_, p_[None, :])
    se = np.sqrt(max(S[0, 0], 1e-12))
    z = stats.norm.ppf(0.5 + level / 2)
    return float(a[0]), float(max(a[0] - z * se, 0)), float(min(a[0] + z * se, 1))


def paired_auc_test(y, a, b):
    """DeLong's test for two correlated AUCs."""
    ok = np.isfinite(a) & np.isfinite(b)
    y_, P = np.asarray(y)[ok].astype(int), np.vstack([np.asarray(a)[ok], np.asarray(b)[ok]])
    if len(np.unique(y_)) < 2:
        return dict(diff=np.nan, low=np.nan, high=np.nan, p=np.nan, n=int(ok.sum()))
    au, S = delong_components(y_, P)
    v = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    d = au[0] - au[1]
    se = np.sqrt(max(v, 1e-12))
    return dict(diff=float(d), low=float(d - 1.96 * se), high=float(d + 1.96 * se), p=float(2 * stats.norm.sf(abs(d) / se)), n=int(ok.sum()))


def paired_spearman_test(y, a, b, B=2000, seed=7):
    """Person bootstrap of the difference of Spearman correlations, shown on the AUC scale (difference / 2)."""
    ok = np.isfinite(a) & np.isfinite(b)
    y_, a_, b_ = np.asarray(y)[ok], np.asarray(a)[ok], np.asarray(b)[ok]

    def f(i):
        return (stats.spearmanr(a_[i], y_[i])[0] - stats.spearmanr(b_[i], y_[i])[0]) / 2

    d = f(np.arange(len(y_)))
    rng = np.random.default_rng(seed)
    bs = np.array([f(rng.integers(0, len(y_), len(y_))) for _ in range(B)])
    se = np.nanstd(bs)
    return dict(diff=float(d), low=float(d - 1.96 * se), high=float(d + 1.96 * se),
                p=float(2 * stats.norm.sf(abs(d) / se)) if se > 0 else np.nan, n=int(ok.sum()))


def spearman_ci(y, p, B=2000, seed=7):
    ok = np.isfinite(p)
    y_, p_ = np.asarray(y)[ok], np.asarray(p)[ok]
    r = stats.spearmanr(p_, y_)[0]
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(B):
        i = rng.integers(0, len(y_), len(y_))
        bs.append(stats.spearmanr(p_[i], y_[i])[0])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return float(r), float(lo), float(hi)


def binary_metrics(y, p, folds):
    """AUPRC and threshold metrics; the threshold of each fold is the outcome prevalence of its training people."""
    y = np.asarray(y, float)
    ok = np.isfinite(p)
    y_, p_, f_ = y[ok].astype(int), np.asarray(p)[ok], np.asarray(folds)[ok]
    pred = np.zeros(len(y_), int)
    for k in np.unique(f_):
        thr = y[(np.asarray(folds) != k) & np.isfinite(p)].mean()
        pred[f_ == k] = (p_[f_ == k] >= thr).astype(int)
    tp, tn = int(((pred == 1) & (y_ == 1)).sum()), int(((pred == 0) & (y_ == 0)).sum())
    fp, fn = int(((pred == 1) & (y_ == 0)).sum()), int(((pred == 0) & (y_ == 1)).sum())
    sens, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    f1 = 2 * prec * sens / max(prec + sens, 1e-12)
    den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = (tp * tn - fp * fn) / den if den > 0 else 0.0
    order = np.argsort(-p_)
    ys = y_[order]
    prec_k = np.cumsum(ys) / np.arange(1, len(ys) + 1)
    ap = float((prec_k * ys).sum() / max(ys.sum(), 1))
    return dict(auprc=ap, balanced_accuracy=(sens + spec) / 2, sensitivity=sens, specificity=spec, f1=f1, mcc=mcc)
