"""Reading your data: a miRNA matrix, an outcome and (optionally) clinical covariates."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .names import build_canon, key_of, stems_of, translate_accessions


def read_table(path, index_col=0):
    p = str(path).lower()
    if p.endswith((".xlsx", ".xls")):
        return pd.read_excel(path, index_col=index_col)
    if p.endswith((".parquet", ".pq")):
        d = pd.read_parquet(path)
        return d.set_index(d.columns[0]) if index_col == 0 else d
    sep = "\t" if p.endswith((".tsv", ".tsv.gz", ".txt", ".txt.gz")) else ","
    return pd.read_csv(path, sep=sep, index_col=index_col, low_memory=False)


def _looks_like_mirnas(names, frac=0.5):
    names = [str(x) for x in names]
    return len(names) > 0 and np.mean([bool(stems_of(x)) for x in names]) >= frac


@dataclass
class Cohort:
    samples: list
    keys: list                          # miRNA keys (stems)
    X: np.ndarray                       # linear abundance, samples x keys
    y: np.ndarray
    kind: str                           # 'binary' or 'continuous'
    groups: np.ndarray
    C: np.ndarray | None = None         # covariates (raw, may contain NaN)
    cnames: list = field(default_factory=list)
    case_label: str = ""
    canon: dict = field(default_factory=dict)
    log: list = field(default_factory=list)
    normalization: str = "none"
    preprocessing: dict = field(default_factory=dict)

    @property
    def L(self):
        return np.log2(self.X + 1.0)


def read_mirna(path, scale="auto", orientation="auto", max_missing=0.2, log=print, normalize="none",
               min_expression=None, min_samples=0.1):
    """-> samples x keys DataFrame of linear abundance and the canonical key map.
    scale: 'abundance' (counts, CPM, normalized intensities), 'log2' (log2 values; converted back as 2^v - 1) or 'auto'.
    orientation: 'samples-in-rows', 'samples-in-columns' or 'auto'.
    normalize: 'none' (default: the values are used as given) or 'cpm' (counts per million of the reads on miRNAs,
    sample by sample). 'auto' applies cpm only to raw read counts (non-negative integers on the abundance scale).
    min_expression, min_samples: keep only miRNA keys whose (normalized, linear) value is at least min_expression in
    at least a fraction min_samples of the samples (off when min_expression is None). Outcome-blind.
    max_missing: miRNA keys missing in more than this fraction of samples are dropped; other missing values are set
    to half the key's smallest positive value.
    The choices made are in K.attrs['preprocessing']."""
    D = read_table(path)
    for axis in ("columns", "index"):
        new, done, unknown = translate_accessions(getattr(D, axis))
        if done:
            setattr(D, axis, pd.Index(new))
            log(f"{done} miRBase accessions translated to miRNA names" + (f" ({unknown} accessions not in miRBase release 22 were left out)" if unknown else ""))
    if orientation == "samples-in-columns" or (orientation == "auto" and not _looks_like_mirnas(D.columns) and _looks_like_mirnas(D.index)):
        D = D.T
    if not _looks_like_mirnas(D.columns, frac=0.2):
        raise SystemExit(f"{path}: no miRNA names recognised in the columns or rows (expected names such as hsa-miR-21-5p)")
    D.index = D.index.astype(str)
    D = D.apply(pd.to_numeric, errors="coerce")
    v = D.values[np.isfinite(D.values)]
    if scale == "auto":
        scale = "log2" if (v.min() < 0 or v.max() <= 32) else "abundance"
        log(f"miRNA values look like {scale} values (min {v.min():.3g}, max {v.max():.3g}); set --scale to override")
    if scale == "log2":
        D = np.power(2.0, D) - 1.0
    D = D.clip(lower=0)
    keep = [i for i, c in enumerate(D.columns) if stems_of(c)]
    dropped = D.shape[1] - len(keep)
    D = D.iloc[:, keep]
    w = D.values[np.isfinite(D.values)]
    raw_counts = bool(scale == "abundance" and w.size > 0 and np.allclose(w, np.round(w)) and w.max() >= 100)
    if normalize == "auto":
        normalize = "cpm" if raw_counts else "none"
        log(f"--normalize auto: {'raw read counts detected, so cpm' if raw_counts else 'no raw counts detected, so none'}")
    elif normalize == "none" and raw_counts:
        log("WARNING: the values look like raw read counts and are not normalized (library size will then affect the "
            "scores). If they are raw counts, add --normalize cpm")
    if normalize == "cpm":
        tot = D.sum(axis=1, min_count=1)
        if (tot <= 0).any() or tot.isna().any():
            bad = list(D.index[(tot <= 0) | tot.isna()][:5])
            raise SystemExit(f"{path}: samples without any miRNA reads cannot be normalized: {bad}")
        D = D.div(tot, axis=0) * 1e6
        log(f"normalization cpm: library sizes on miRNAs median {tot.median():,.0f} (range {tot.min():,.0f} to {tot.max():,.0f})")
    elif normalize != "none":
        raise SystemExit(f"unknown normalization '{normalize}' (cpm, none or auto)")
    feats = [str(c) for c in D.columns]
    canon = build_canon([feats])
    cols = {}
    for i, f in enumerate(feats):
        cols.setdefault(key_of(f, canon), []).append(i)
    V = D.values
    K = pd.DataFrame({k: pd.DataFrame(V[:, v]).sum(axis=1, min_count=1).values for k, v in cols.items()}, index=D.index)
    if K.index.duplicated().any():
        raise SystemExit(f"{path}: sample names are not unique ({K.index[K.index.duplicated()][:5].tolist()} ...)")
    miss = K.isna().mean()
    K = K.loc[:, miss <= max_missing]
    for c in K.columns:
        s = K[c]
        if s.isna().any():
            pos = s[s > 0]
            K[c] = s.fillna(0.5 * pos.min() if len(pos) else 0.0)
    K = K.loc[:, K.std() > 0]
    n_before_filter = K.shape[1]
    if min_expression is not None:
        keep_k = (K >= float(min_expression)).mean() >= float(min_samples)
        K = K.loc[:, keep_k]
        log(f"expression filter: {int(keep_k.sum())} of {n_before_filter} miRNA keys have a value >= {min_expression:g} in "
            f">= {float(min_samples):.0%} of samples")
        if K.shape[1] < 10:
            raise SystemExit("fewer than 10 miRNA keys pass the expression filter; lower --min-expression or --min-samples")
    K.attrs["normalization"] = normalize
    K.attrs["preprocessing"] = dict(scale=scale, normalize=normalize, raw_counts_detected=raw_counts,
                                    min_expression=min_expression, min_samples=min_samples if min_expression is not None else None,
                                    max_missing=max_missing, keys_before_expression_filter=n_before_filter, keys=K.shape[1])
    log(f"miRNA matrix: {K.shape[0]} samples, {len(feats)} miRNA features -> {K.shape[1]} miRNA keys "
        f"(arms and paralogues summed; {dropped} non-miRNA columns ignored; " + (f"keys with > {max_missing:.0%} missing values dropped)" if max_missing < 1 else "no missing-value filter)"))
    return K, canon


def read_outcome(path, column=None, case=None, sample_col=None, group_col=None):
    O = read_table(path, index_col=None)
    sc = sample_col or O.columns[0]
    O[sc] = O[sc].astype(str)
    col = column or next(c for c in O.columns if c not in (sc, group_col))
    if col not in O.columns:
        raise SystemExit(f"outcome column '{col}' not in {list(O.columns)}")
    O = O[O[col].notna()]
    vals = O[col]
    uniq = sorted(pd.unique(vals.astype(str)))
    if len(uniq) < 2:
        raise SystemExit("the outcome has a single value")
    if len(uniq) == 2:
        if case is None:
            low = [u.lower() for u in uniq]
            for cand in ("1", "case", "yes", "true", "ad", "disease", "patient", "positive", "late", "dead"):
                if cand in low:
                    case = uniq[low.index(cand)]
                    break
        if case is None:
            raise SystemExit(f"binary outcome with values {uniq}: say which is the case group with --case")
        y = (vals.astype(str) == str(case)).astype(float).values
        kind = "binary"
    else:
        num = pd.to_numeric(vals, errors="coerce")
        if num.isna().any():
            raise SystemExit(f"outcome '{col}' has {len(uniq)} non-numeric values; give a binary or a numeric (ordinal) outcome")
        y, kind, case = num.values.astype(float), "continuous", ""
    groups = O[group_col].astype(str).values if group_col else O[sc].values
    return pd.DataFrame({"sample": O[sc].values, "y": y, "group": groups}), kind, str(case)


def read_covariates(path, sample_col=None, columns=None):
    C = read_table(path, index_col=None)
    sc = sample_col or C.columns[0]
    C[sc] = C[sc].astype(str)
    C = C.set_index(sc)
    if columns:
        C = C[columns]
    out = []
    for c in C.columns:
        s = C[c]
        num = pd.to_numeric(s, errors="coerce")
        if num.notna().sum() >= 0.9 * s.notna().sum():
            out.append(num.rename(c))
        else:
            d = pd.get_dummies(s.astype("category"), prefix=c, drop_first=True, dtype=float)
            d[s.isna()] = np.nan
            out.append(d)
    return pd.concat(out, axis=1)


def assemble(mirna_path, outcome_path, outcome_column=None, case=None, covariates_path=None, covariate_columns=None,
             sample_col=None, group_col=None, scale="auto", orientation="auto", log=print, normalize="none",
             min_expression=None, min_samples=0.1, max_missing=0.2):
    K, canon = read_mirna(mirna_path, scale=scale, orientation=orientation, log=log, normalize=normalize,
                          min_expression=min_expression, min_samples=min_samples, max_missing=max_missing)
    O, kind, case = read_outcome(outcome_path, outcome_column, case, sample_col, group_col)
    common = [s for s in O["sample"] if s in K.index]
    if len(common) < 30:
        if len(common) < 0.5 * min(len(K.index), len(O)):
            raise SystemExit(f"only {len(common)} samples are in both the miRNA matrix ({len(K.index)} samples) and the outcome file "
                             f"({len(O)} samples): the sample IDs must match exactly (first column, or --sample-column)")
        raise SystemExit(f"{len(common)} samples have both miRNA data and an outcome; miRBurden needs at least 30 "
                         "(and 10 in each outcome group)")
    O = O.set_index("sample").loc[common]
    C, cn = None, []
    if covariates_path:
        Cd = read_covariates(covariates_path, sample_col, covariate_columns)
        Cd = Cd.reindex(common)
        Cd = Cd.loc[:, Cd.notna().mean() >= 0.5]
        C, cn = Cd.values.astype(float), list(Cd.columns)
        log(f"covariates: {', '.join(cn)} (missing values are filled with the training median inside each fold)")
    X = K.loc[common].values.astype(np.float64)
    y = O["y"].values.astype(float)
    msg = (f"{len(common)} samples; outcome: {'binary, ' + str(int(y.sum())) + ' cases' if kind == 'binary' else 'ordinal/continuous (Spearman)'}"
           + (f" (case = '{case}')" if case else ""))
    log(msg)
    if kind == "binary" and min(y.sum(), len(y) - y.sum()) < 10:
        raise SystemExit("fewer than 10 samples in one outcome group: too few for 10-fold cross-validation")
    return Cohort(samples=common, keys=list(K.columns), X=X, y=y, kind=kind, groups=O["group"].values.astype(str),
                  C=C, cnames=cn, case_label=case, canon=canon, normalization=K.attrs.get("normalization", "none"),
                  preprocessing=dict(K.attrs.get("preprocessing", {})))


def target_matrix(pairs, canon, keys, genes):
    """Binary target map on the cohort's miRNA keys x the gene universe (a resource miRNA is mapped to its stem)."""
    kpos = {k: i for i, k in enumerate(keys)}
    gpos = {g: i for i, g in enumerate(genes)}
    rows, cols, cache = [], [], {}
    for mk, g in zip(pairs.mkey.values, pairs.gene.values):
        gi = gpos.get(g)
        if gi is None:
            continue
        if mk not in cache:
            st = stems_of(mk)
            cache[mk] = kpos.get(canon.get(st[0], st[0])) if st else None
        ki = cache[mk]
        if ki is not None:
            rows.append(ki)
            cols.append(gi)
    import scipy.sparse as sp
    A = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(keys), len(genes)))
    A.data[:] = 1.0
    A.sum_duplicates()
    A.data = np.minimum(A.data, 1.0)
    return A


def sets_matrix(rows, genes):
    import scipy.sparse as sp
    gpos = {g: i for i, g in enumerate(genes)}
    r, c = [], []
    for i, (_, g) in enumerate(rows):
        idx = [gpos[x] for x in g if x in gpos]
        r += [i] * len(idx)
        c += idx
    return sp.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(len(rows), len(genes)))


def safe_name(s):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(s))[:150]


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p
