"""Outcome-free mode: pathway burden scores for every sample from the miRNA matrix alone, and optional analyses.

No outcome, no disease label and no learning are involved. A configuration (target map, dilution, gene-set collection,
gene weight, scoring rule) is chosen by you, or by default following the design rules of the paper, and every sample's
pathway burden scores are computed with it. Scores are standardized on the reference samples (all samples unless you
name a reference group such as healthy controls): 0 is the reference average and the unit is one reference SD.

Optional analyses, each switched on by its own option: comparison of groups, association with traits, adjustment for
covariates, clustering of samples by pathway profile, and a specificity check against degree-preserving rewired target
maps (the paper's test of whether a pathway association depends on which genes the miRNAs actually target).
"""
from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats as ss

from . import core
from .data import read_covariates, read_table, sets_matrix, target_matrix
from .engine import config_parts, fit_features, parse_cid

# defaults when no outcome is given: the average design rules of the paper (Results, "design rules")
MAP_ORDER = [r"^consensus_mirtarbase_tarbase$", r"^mirtarbase_.*_strong$", r"^mirtarbase_.*_all$", r"^tarbase_all$",
             r"^targetscan$", r"^msigdb_mirdb$", r"^tarbase_high$"]
COLLECTION_ORDER = ["GOBP", "GOMF", "KEGG", "REACTOME"]
PLATFORM_SCORING = {"array": "SUM", "sequencing": "LOGSUM"}


def slug(cid):
    return re.sub(r"[^A-Za-z0-9.]+", "_", cid).strip("_")


def default_map(names):
    for rx in MAP_ORDER:
        hit = sorted(n for n in names if re.search(rx, n))
        if hit:
            return hit[-1]
    return sorted(names)[0]


def default_collection(names):
    return next((c for c in COLLECTION_ORDER if c in names), sorted(names)[0])


def configurations(res, maps=None, dilutions=None, collections=None, weights=None, scoring=None, platform=None,
                   explicit=None):
    """The configurations to compute: explicit IDs (as printed by 'mirburden run'), or every combination of the chosen
    parts, with the paper's default for each part not given."""
    if explicit:
        out = []
        for q in explicit:
            m, a, c, w, M = parse_cid(q)
            for part, pool in ((m, res.maps), (c, res.collections), (w, res.weights)):
                if part not in pool:
                    raise SystemExit(f"configuration {q}: '{part}' is not in the resources (available: {', '.join(pool)})")
            if M not in core.METHODS:
                raise SystemExit(f"configuration {q}: unknown scoring rule {M}")
            out.append(q)
        return out
    is_all = lambda v: v is not None and [str(x).lower() for x in v] == ["all"]  # noqa: E731
    maps = list(res.maps) if is_all(maps) else (maps or [default_map(list(res.maps))])
    dil = list(core.ALPHAS) if is_all(dilutions) else ([float(x) for x in dilutions] if dilutions else [1.0])
    colls = list(res.collections) if is_all(collections) else (
        [c.upper() for c in collections] if collections else [default_collection(list(res.collections))])
    ws = list(res.weights) if is_all(weights) else ([w.upper() for w in weights] if weights else ["UNIFORM"])
    if is_all(scoring):
        rules = list(core.METHODS)
    elif scoring:
        rules = [s.upper() for s in scoring]
    else:
        rules = [PLATFORM_SCORING.get(platform or "array")]
    if any(not 0 <= a <= 1 for a in dil):
        raise SystemExit("dilutions must lie between 0 and 1")
    bad = [r for r in rules if r not in core.METHODS]
    if bad:
        raise SystemExit(f"unknown scoring rule(s) {bad} (choose from {', '.join(core.METHODS)})")
    for c in colls:
        if c not in res.collections:
            raise SystemExit(f"collection {c} not found; available: {', '.join(res.collections)}")
    for m in maps:
        if m not in res.maps:
            raise SystemExit(f"target map {m} not found; available: {', '.join(res.maps)}")
    for w in ws:
        if w not in res.weights:
            raise SystemExit(f"gene weight {w} not found; available: {', '.join(res.weights)}")
    return [f"{m}@{float(a):g}|{c}|{w}|{M}" for m in maps for a in dil for c in colls for w in ws for M in rules
            if not (M == "PLAGE" and len(res.collections[c]) > core.PLAGE_MAX_PATHWAYS)]


# ---------------------------------------------------------------------------------------------- degree-preserving rewiring
def curveball(A, seed, rounds=5):
    """Degree-preserving randomisation of a binary miRNA x gene map (curveball algorithm, Strona et al. 2014): every
    miRNA keeps its number of targets and every gene its number of targeting miRNAs; which pairs are linked is shuffled."""
    rng = np.random.default_rng(seed)
    A = sp.csr_matrix(A)
    rows = [set(A.indices[A.indptr[i]:A.indptr[i + 1]].tolist()) for i in range(A.shape[0])]
    live = [i for i, r in enumerate(rows) if r]
    if len(live) < 2:
        return A.copy()
    for _ in range(rounds * len(live)):
        i, j = rng.choice(live, 2, replace=False)
        a, b = rows[i], rows[j]
        ui, uj = a - b, b - a
        if not ui or not uj:
            continue
        pool = list(ui | uj)
        rng.shuffle(pool)
        k = len(ui)
        shared = a & b
        rows[i] = shared | set(pool[:k])
        rows[j] = shared | set(pool[k:])
    r_idx = np.concatenate([np.full(len(r), i) for i, r in enumerate(rows) if r])
    c_idx = np.concatenate([np.fromiter(r, int) for r in rows if r])
    return sp.csr_matrix((np.ones(len(r_idx), np.float32), (r_idx, c_idx)), shape=A.shape)


# ---------------------------------------------------------------------------------------------- scores
class Profile:
    """Pathway burden scores of a set of samples under chosen configurations."""

    def __init__(self, samples, keys, X, canon, resources, reference=None, log=print):
        self.samples, self.keys, self.X, self.canon, self.r, self.log = list(samples), list(keys), X, canon, resources, log
        self.L = np.log2(X + 1.0)
        self.ref = np.ones(len(samples), bool) if reference is None else np.asarray(reference, bool)
        if self.ref.sum() < 10:
            raise SystemExit(f"only {int(self.ref.sum())} reference samples; at least 10 are needed to standardize the scores")
        self._maps, self._colls = {}, {}

    def target(self, m):
        if m not in self._maps:
            self._maps[m] = target_matrix(self.r.maps[m], self.canon, self.keys, self.r.genes)
        return self._maps[m]

    def collection(self, c):
        if c not in self._colls:
            self._colls[c] = sets_matrix(self.r.collections[c], self.r.genes)
        return self._colls[c]

    def scores(self, cid, T=None):
        """Scores of every sample (DataFrame samples x pathways), raw sums for SUM, and per-pathway information.
        T: a target map to use instead of the resource's (for the rewiring check)."""
        m, alpha, coll, wn, M = parse_cid(cid)
        T0 = self.target(m) if T is None else T
        if T is None and (np.diff(T0.indptr) > 0).sum() < 10:
            raise SystemExit(f"target map {m}: fewer than 10 of your miRNAs have targets")
        A = core.dilute(T0, alpha)
        Sc = self.collection(coll)
        if M == "PLAGE" and Sc.shape[0] > core.PLAGE_MAX_PATHWAYS:
            raise SystemExit(f"PLAGE is limited to collections of up to {core.PLAGE_MAX_PATHWAYS} pathways ({coll} has {Sc.shape[0]})")
        w = self.r.weights[wn]
        P0 = config_parts(A, Sc, w, "ZIDF" if M == "ZIDF" else "SUM")
        if P0 is None:
            raise SystemExit(f"configuration {cid}: fewer than 5 usable pathways")
        if M == "LOGSUM":
            P0["Sw"] = sp.csr_matrix(Sc[P0["cols"]].multiply(np.asarray(w, np.float32)[None, :]))
        raw, good = core.sum_scores(self.X, P0["Wm"])
        allp = np.ones(len(self.samples), bool)
        _, F, par = fit_features(M, P0, self.X, self.L, self.ref, allp, good)
        cols = P0["cols"][good] if M == "SUM" else P0["cols"]
        names = [self.r.collections[coll][i][0] for i in cols]
        S = pd.DataFrame(F, index=self.samples, columns=names)
        keep = np.isfinite(S.values).all(0) & (S.std().values > 0)
        S = S.loc[:, keep]
        out = dict(cid=cid, method=M, scores=S)
        if T is None:
            Wsel = P0["Wm"][:, good] if M == "SUM" else P0["Wm"]
            Wsel = Wsel[:, keep]
            if M == "SUM":
                out["raw"] = pd.DataFrame(raw[:, good][:, keep], index=self.samples, columns=S.columns)
            sizes = np.asarray(Sc[cols].sum(1)).ravel()[keep]
            tg = np.asarray((A > 0).sum(0)).ravel() > 0
            targeted = np.asarray(sp.csr_matrix(Sc[cols]) @ (tg & (np.asarray(w) != 0)).astype(float)).ravel()[keep]
            out["pathways"] = pd.DataFrame({"pathway": S.columns, "collection": coll, "genes": sizes.astype(int),
                                            "targeted_genes": targeted.astype(int),
                                            "targeting_mirnas": (Wsel > 0).sum(0).astype(int)})
            # miRNA drivers: the share of each miRNA in a pathway score (linear rules)
            if M in ("SUM", "ZSUM", "ZIDF"):
                base = self.X if M == "SUM" else core.apply_z(self.L, core.fit_z(self.L[self.ref]))
                Wx = Wsel if M != "ZIDF" else (P0["Wz"][:, keep] if P0.get("Wz") is not None else Wsel)
                out["drivers"] = (base, Wx)
        return out


def top_pathways(res, keys, n_top=10, n_mirnas=3):
    """Each sample's pathways with the highest burden (score relative to the reference) and, for linear scoring rules,
    the miRNAs that contribute most to that pathway in that sample."""
    S = res["scores"]
    V = S.values
    rows = []
    drivers = res.get("drivers")
    for i, s in enumerate(S.index):
        order = np.argsort(-V[i])[:n_top]
        for r, j in enumerate(order, 1):
            row = dict(sample=s, rank=r, pathway=S.columns[j], score=float(V[i, j]))
            if drivers is not None:
                base, Wx = drivers
                c = base[i] * Wx[:, j]
                top = np.argsort(-c)[:n_mirnas]
                row["top_mirnas"] = ", ".join(keys[k] for k in top if c[k] > 0)
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------- analyses
def bh(p):
    p = np.asarray(p, float)
    q = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if ok.sum():
        pv = p[ok]
        o = np.argsort(pv)
        r = pv[o] * ok.sum() / (np.arange(ok.sum()) + 1)
        r = np.minimum.accumulate(r[::-1])[::-1]
        q[np.where(ok)[0][o]] = np.clip(r, 0, 1)
    return q


def _design(C):
    """Covariates -> numeric design with intercept (missing values set to the column median)."""
    C = C.astype(float)
    C = C.fillna(C.median())
    C = C.loc[:, C.std() > 0]
    return np.column_stack([np.ones(len(C)), C.values]) if C.shape[1] else np.ones((len(C), 1))


def _residualize(Y, Z):
    beta, *_ = np.linalg.lstsq(Z, Y, rcond=None)
    return Y - Z @ beta


def compare_groups(S, groups, covariates=None, order=None):
    """Pathway scores between groups. Two groups: Mann-Whitney test, AUC (probability that a sample of the second group
    scores higher than one of the first), difference of means in reference SD; with covariates, a linear model
    score ~ group + covariates (t test of the group). More groups: Kruskal-Wallis (with covariates: F test of the group
    terms). Benjamini-Hochberg FDR over pathways."""
    g = pd.Series(groups, index=S.index).astype(str)
    levels = order or sorted(g.unique())
    missing = [l for l in levels if l not in set(g)]
    if missing:
        raise SystemExit(f"groups {missing} not found (groups: {', '.join(sorted(g.unique()))})")
    keep = g.isin(levels).values
    S, g = S.loc[keep], g[keep]
    if covariates is not None:
        covariates = covariates.loc[keep]
    if len(levels) < 2:
        raise SystemExit("the group comparison needs at least two groups")
    sizes = g.value_counts()
    small = [l for l in levels if sizes.get(l, 0) < 3]
    if small:
        raise SystemExit(f"groups with fewer than 3 samples: {small}")
    V = S.values
    out = pd.DataFrame({"pathway": S.columns})
    if len(levels) == 2:
        a, b = (g == levels[0]).values, (g == levels[1]).values
        U, p = ss.mannwhitneyu(V[b], V[a], axis=0, alternative="two-sided")
        out["comparison"] = f"{levels[1]} vs {levels[0]}"
        out[f"mean_{levels[0]}"] = V[a].mean(0)
        out[f"mean_{levels[1]}"] = V[b].mean(0)
        out["difference"] = V[b].mean(0) - V[a].mean(0)
        out["auc"] = U / (a.sum() * b.sum())
        out["p"] = p
        if covariates is not None:
            Z = np.column_stack([_design(covariates), b.astype(float)])
            beta, *_ = np.linalg.lstsq(Z, V, rcond=None)
            res = V - Z @ beta
            df = len(V) - Z.shape[1]
            s2 = (res ** 2).sum(0) / df
            se = np.sqrt(s2 * np.linalg.inv(Z.T @ Z)[-1, -1])
            t = beta[-1] / se
            out["adjusted_difference"] = beta[-1]
            out["p"] = 2 * ss.t.sf(np.abs(t), df)
            out["test"] = "linear model with covariates"
        else:
            out["test"] = "Mann-Whitney"
    else:
        idx = [(g == l).values for l in levels]
        for l, ix in zip(levels, idx):
            out[f"mean_{l}"] = V[ix].mean(0)
        if covariates is None:
            out["p"] = [ss.kruskal(*[V[ix, j] for ix in idx]).pvalue for j in range(V.shape[1])]
            out["test"] = "Kruskal-Wallis"
        else:
            Z0 = _design(covariates)
            D = np.column_stack([ix.astype(float) for ix in idx[1:]])
            Z1 = np.column_stack([Z0, D])
            r0 = _residualize(V, Z0)
            r1 = _residualize(V, Z1)
            df1, df2 = D.shape[1], len(V) - Z1.shape[1]
            F = (((r0 ** 2).sum(0) - (r1 ** 2).sum(0)) / df1) / ((r1 ** 2).sum(0) / df2)
            out["p"] = ss.f.sf(F, df1, df2)
            out["test"] = "linear model with covariates (F test)"
        out["comparison"] = " / ".join(levels)
    out["fdr"] = bh(out["p"].values)
    return out.sort_values("p").reset_index(drop=True)


def associate_traits(S, T, covariates=None):
    """Spearman correlation of every pathway score with every trait; with covariates, the partial Spearman correlation
    (ranks residualized on the covariates). Benjamini-Hochberg FDR over pathways, per trait."""
    out = []
    R = S.rank().values
    for col in T.columns:
        t = pd.to_numeric(T[col], errors="coerce")
        ok = t.notna().values
        if ok.sum() < 10:
            raise SystemExit(f"trait {col}: fewer than 10 samples with a value")
        rt = t[ok].rank().values
        cv = None
        if covariates is not None:
            cv = covariates[[c for c in covariates.columns if c != col and not str(c).startswith(f"{col}_")]]
            if cv.shape[1] == 0:
                cv = None
        Z = _design(cv.loc[ok]) if cv is not None else np.ones((ok.sum(), 1))
        Rs = _residualize(R[ok], Z)
        rt = _residualize(rt[:, None], Z).ravel()
        num = rt @ Rs
        den = np.sqrt((rt ** 2).sum() * (Rs ** 2).sum(0))
        rho = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
        df = ok.sum() - 2 - (Z.shape[1] - 1)
        tt = rho * np.sqrt(df / np.clip(1 - rho ** 2, 1e-12, None))
        p = 2 * ss.t.sf(np.abs(tt), df)
        d = pd.DataFrame({"trait": col, "pathway": S.columns, "rho": rho, "p": p, "n": int(ok.sum()),
                          "adjusted_for": ", ".join(map(str, cv.columns)) if cv is not None else ""})
        d["fdr"] = bh(d.p.values)
        out.append(d.sort_values("p"))
    return pd.concat(out, ignore_index=True)


def pca(S, n=5):
    from sklearn.decomposition import PCA
    Z = (S - S.mean()) / S.std().replace(0, 1)
    k = int(min(n, Z.shape[0] - 1, Z.shape[1]))
    p = PCA(k, random_state=0).fit(Z.values)
    pcs = pd.DataFrame(p.transform(Z.values), index=S.index, columns=[f"PC{i + 1}" for i in range(k)])
    return pcs, p.explained_variance_ratio_


def cluster(S, k="auto", seed=1):
    """k-means on the leading principal components of the pathway scores; k chosen by silhouette (2 to 8) when 'auto'."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    pcs, _ = pca(S, n=10)
    Xp = pcs.values
    tried = {}
    ks = range(2, min(8, len(S) - 1) + 1) if k == "auto" else [int(k)]
    best = None
    for kk in ks:
        lab = KMeans(kk, n_init=20, random_state=seed).fit_predict(Xp)
        sil = silhouette_score(Xp, lab) if len(set(lab)) > 1 else np.nan
        tried[kk] = sil
        if best is None or (np.isfinite(sil) and sil > best[1]):
            best = (kk, sil, lab)
    kk, sil, lab = best
    labels = pd.Series(lab + 1, index=S.index, name="cluster")
    Z = (S - S.mean()) / S.std().replace(0, 1)
    prof = Z.groupby(labels).mean().T
    rows = []
    for c in prof.columns:
        top = prof[c].sort_values(ascending=False)
        rows.append(dict(cluster=c, samples=int((labels == c).sum()),
                         highest_pathways="; ".join(top.index[:5]), lowest_pathways="; ".join(top.index[::-1][:5])))
    return labels, prof, pd.DataFrame(rows), dict(k=kk, silhouette=float(sil), silhouette_by_k={int(a): float(b) for a, b in tried.items()})


def signed_z(p, sign=None):
    """z statistic from a two-sided P value and the sign of the effect (unsigned when no sign is given)."""
    p = np.clip(np.asarray(p, float), 1e-300, 1.0)
    if sign is None:
        return ss.norm.isf(p)
    return np.sign(np.asarray(sign, float)) * ss.norm.isf(p / 2)


def specificity(profile, cid, z_fns, n_rewired, seed=1, log=print):
    """Do the real targets give stronger pathway associations than target maps of the same shape? (as in the paper)

    The scores are rebuilt on n_rewired degree-preserving rewired maps (every miRNA keeps its number of targets and
    every gene its number of targeting miRNAs). z_fns: {analysis: function(scores) -> DataFrame with the signed z and
    the P value of every pathway's association}.
      - per pathway, as in the paper (Supplementary Note S7): the deviation of the real-map z from the mean of the
        rewired-map z values, in rewired-map SDs; two-sided P and Benjamini-Hochberg FDR over all pathways. A pathway is
        map-specific when its association is significant (FDR < 0.05) and its specificity FDR is below 0.05;
      - global: the number of pathways at FDR < 0.05 with the real map against the same number with each rewired map,
        P = (1 + rewired maps with at least as many) / (1 + rewired maps)."""
    m = parse_cid(cid)[0]
    real = profile.scores(cid)["scores"]
    r0 = {k: f(real) for k, f in z_fns.items()}
    n0 = {k: int((bh(v["p"].values) < 0.05).sum()) for k, v in r0.items()}
    Z = {k: [] for k in z_fns}
    counts = {k: [] for k in z_fns}
    T = profile.target(m)
    for r in range(n_rewired):
        try:
            Sr = profile.scores(cid, T=curveball(T, seed + r))["scores"]
        except SystemExit:
            continue
        for k, f in z_fns.items():
            v = f(Sr)
            counts[k].append(int((bh(v["p"].values) < 0.05).sum()))
            Z[k].append(v["z"].reindex(r0[k].index))
        if (r + 1) % max(1, n_rewired // 5) == 0:
            log(f"    rewired maps: {r + 1}/{n_rewired}")
    out = {}
    for k in z_fns:
        Zr = pd.concat(Z[k], axis=1) if Z[k] else pd.DataFrame(index=r0[k].index)
        mu, sd = Zr.mean(axis=1), Zr.std(axis=1)
        zs = (r0[k]["z"] - mu) / sd.where(sd > 0)
        ps = pd.Series(2 * ss.norm.sf(np.abs(zs.values)), index=zs.index)
        c = np.array(counts[k])
        out[k] = dict(table=pd.DataFrame({"pathway": zs.index, "z_real_map": r0[k]["z"].values, "z_rewired_mean": mu.values,
                                          "z_rewired_sd": sd.values, "z_specificity": zs.values, "p_specificity": ps.values,
                                          "fdr_specificity": bh(ps.values)}),
                      real_fdr_significant=n0[k], rewired_fdr_significant_mean=float(c.mean()) if len(c) else np.nan,
                      rewired_fdr_significant_max=int(c.max()) if len(c) else None,
                      p_global=float((1 + (c >= n0[k]).sum()) / (1 + len(c))), rewired_maps=len(c))
    return out


def read_ids(path):
    """Sample IDs from a file: one per line, or the first column of a table."""
    p = str(path)
    if p.lower().endswith((".csv", ".tsv", ".xlsx", ".xls")):
        return set(read_table(path, index_col=None).iloc[:, 0].astype(str))
    with open(path) as fh:
        return {ln.strip().split("\t")[0].split(",")[0] for ln in fh if ln.strip()}


def read_annotation(path, sample_col=None):
    A = read_table(path, index_col=None)
    sc = sample_col or A.columns[0]
    A[sc] = A[sc].astype(str)
    return A.set_index(sc)


def covariates_for(path, samples, sample_col=None, columns=None):
    C = read_covariates(path, sample_col, columns).reindex(samples)
    if C.isna().all().any():
        raise SystemExit(f"covariates {list(C.columns[C.isna().all()])} have no value for these samples")
    return C


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p


# ---------------------------------------------------------------------------------------------- figures and report
def _fig_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200,
                         "savefig.bbox": "tight", "font.family": "DejaVu Sans"})
    return plt


def figures(outdir, S, pcs, var, color=None, color_name="", comp=None, labels=None):
    plt = _fig_setup()
    fd = ensure_dir(os.path.join(outdir, "figures"))
    palette = ["#1f5fa8", "#d0641a", "#2e8b57", "#8e44ad", "#b03a2e", "#7f8c8d", "#c29d0b", "#17a2b8"]
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
    # PCA
    fig, ax = plt.subplots(figsize=(4.0, 3.4))
    if color is not None:
        lv = list(pd.unique(color.dropna()))
        for i, l in enumerate(lv[:8]):
            ix = (color == l).values
            ax.scatter(pcs.PC1[ix], pcs.PC2[ix], s=9, alpha=0.7, color=palette[i], marker=markers[i], label=f"{l} ({ix.sum()})", lw=0)
        ax.legend(frameon=False, fontsize=7, title=color_name, title_fontsize=7)
    else:
        ax.scatter(pcs.PC1, pcs.PC2, s=9, alpha=0.6, color=palette[0], lw=0)
    ax.set_xlabel(f"PC1 ({100 * var[0]:.0f}% of variance)")
    ax.set_ylabel(f"PC2 ({100 * var[1]:.0f}% of variance)" if len(var) > 1 else "PC2")
    ax.set_title("Samples by pathway burden profile", loc="left")
    fig.savefig(os.path.join(fd, "pca.png"))
    plt.close(fig)
    # heatmap of the most variable pathways
    top = S.var().sort_values(ascending=False).index[:40]
    order = S.index
    if labels is not None:
        order = labels.sort_values(kind="mergesort").index
    elif color is not None:
        order = color.sort_values(kind="mergesort").index
    M = S.loc[order, top].T.clip(-3, 3)
    fig, ax = plt.subplots(figsize=(6.4, 0.16 * len(top) + 1.2))
    im = ax.imshow(M.values, aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3, interpolation="nearest")
    ax.set_yticks(range(len(top)), [t[:60] for t in top], fontsize=6)
    ax.set_xticks([])
    ax.set_xlabel(f"{len(order)} samples" + (" (ordered by cluster)" if labels is not None else (f" (ordered by {color_name})" if color is not None else "")))
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    cb.set_label("burden score (reference SD)", fontsize=7)
    ax.set_title("The 40 most variable pathways", loc="left")
    fig.savefig(os.path.join(fd, "heatmap_top_pathways.png"))
    plt.close(fig)
    # volcano for two groups
    if comp is not None and "difference" in comp:
        fig, ax = plt.subplots(figsize=(4.0, 3.4))
        d = comp["adjusted_difference"] if "adjusted_difference" in comp else comp["difference"]
        lp = -np.log10(np.clip(comp["p"].values, 1e-300, 1))
        sig = comp["fdr"].values < 0.05
        ax.scatter(d[~sig], lp[~sig], s=6, color="#9a9a9a", lw=0, label="FDR >= 0.05")
        ax.scatter(d[sig], lp[sig], s=8, color="#1f5fa8", lw=0, label="FDR < 0.05")
        names = []
        for k, j in enumerate(np.argsort(-lp)[:5], 1):
            ax.annotate(str(k), (d.iloc[j], lp[j]), fontsize=6, xytext=(-3 if d.iloc[j] > 0 else 3, 2),
                        textcoords="offset points", ha="right" if d.iloc[j] > 0 else "left")
            names.append(f"{k}  {comp['pathway'].iloc[j][:70]}")
        fig.text(0.02, -0.02, "\n".join(names), fontsize=6, va="top", ha="left", family="DejaVu Sans")
        ax.axvline(0, color="black", lw=0.6)
        ax.set_xlabel(f"Difference in burden ({comp['comparison'].iloc[0]}, reference SD)")
        ax.set_ylabel("-log10 P")
        ax.set_title("Pathways that differ between groups", loc="left")
        ax.legend(frameon=False, fontsize=7)
        fig.savefig(os.path.join(fd, "group_comparison.png"))
        plt.close(fig)


def describe_cid(cid):
    m, a, c, w, M = parse_cid(cid)
    return f"target map {m}, dilution {a:g}, gene sets {c}, gene weight {w}, scoring {M}"


# ---------------------------------------------------------------------------------------------- the whole run
def run_profile(a, log):
    import json
    from . import __version__
    from .data import read_mirna
    from .resources import load_resources
    out = ensure_dir(a.out)
    K, canon = read_mirna(a.mirna, scale=a.scale, orientation=a.orientation, log=log, normalize=a.normalize,
                          min_expression=a.min_expression, min_samples=a.min_samples, max_missing=a.max_missing)
    samples = list(K.index)
    if len(samples) < 10:
        raise SystemExit(f"only {len(samples)} samples; at least 10 are needed")
    res = load_resources(a.resources, a.maps, a.collections, a.weights, evidence_maps=not a.no_evidence_maps, log=log)
    ann = read_annotation(a.annotation, a.sample_column).reindex(samples) if a.annotation else None
    needs_ann = [o for o, v in (("--compare", a.compare), ("--correlate", a.correlate), ("--adjust-for", a.adjust_for)) if v]
    if needs_ann and ann is None:
        raise SystemExit(f"{', '.join(needs_ann)} need an --annotation file (sample ID in the first column)")
    if ann is not None:
        n_ann = int(ann.notna().any(axis=1).sum())
        log(f"annotation: {n_ann} of {len(samples)} samples have annotation values; columns: {', '.join(map(str, ann.columns))}")
        for col in (a.correlate or []) + (a.adjust_for or []) + ([a.compare] if a.compare else []):
            if col not in ann.columns:
                raise SystemExit(f"column '{col}' not in the annotation file (columns: {', '.join(map(str, ann.columns))})")
    # reference
    ref, ref_desc = None, "all samples"
    if a.reference:
        if "=" not in a.reference or ann is None:
            raise SystemExit("--reference needs the form COLUMN=VALUE and an --annotation file")
        col, val = a.reference.split("=", 1)
        if col not in ann.columns:
            raise SystemExit(f"--reference: column '{col}' not in the annotation file")
        ref = (ann[col].astype(str) == val).values
        if ref.sum() == 0:
            vals = ", ".join(sorted(ann[col].dropna().astype(str).unique())[:20])
            raise SystemExit(f"--reference: no sample has {col} = {val} (values in that column: {vals})")
        ref_desc = f"samples with {col} = {val} ({int(ref.sum())})"
    elif a.reference_samples:
        ids = read_ids(a.reference_samples)
        ref = np.array([s in ids for s in samples])
        ref_desc = f"samples listed in {os.path.basename(a.reference_samples)} ({int(ref.sum())})"
    log(f"scores are standardized on the reference: {ref_desc}")
    prof = Profile(samples, list(K.columns), K.values.astype(float), canon, res, reference=ref, log=log)
    if a.all_configurations:
        a.maps = a.dilutions = a.collections = a.weights = a.scoring = ["all"]
    cids = configurations(res, a.maps, a.dilutions, a.collections, a.weights, a.scoring, a.platform, a.configuration)
    many = len(cids) > 5
    ext = ".tsv.gz" if (a.compress or many) else ".tsv"
    log(f"{len(cids)} configuration(s)" + (": " + "; ".join(cids) if len(cids) <= 10 else
        f" (every combination of {len(set(parse_cid(q)[0] for q in cids))} maps, dilutions, collections, weights and "
        "scoring rules; PLAGE only for collections of up to 1,000 pathways)"))
    if many:
        log(f"  many configurations: score tables are gzipped, and figures are drawn for the first 5 only (--figures-all for every one)")
    covs = None
    if a.adjust_for:
        covs = covariates_for(a.annotation, samples, a.sample_column, a.adjust_for)
    summary = dict(version=__version__, samples=len(samples), mirna_keys=len(K.columns), reference=ref_desc,
                   preprocessing=dict(K.attrs.get("preprocessing", {})), configurations={}, analyses={},
                   settings={k: (v if not isinstance(v, (set,)) else list(v)) for k, v in vars(a).items() if k != "func"})
    sections = []
    for cid in cids:
        d = out if len(cids) == 1 else ensure_dir(os.path.join(out, "configurations", slug(cid)))
        log(f"configuration {cid} ({describe_cid(cid)})")
        r = prof.scores(cid)
        S = r["scores"]
        info = r["pathways"].copy()
        info["mean_score"] = S.mean().values
        info["sd_score"] = S.std().values
        S.rename_axis("sample").to_csv(os.path.join(d, "pathway_scores" + ext), sep="\t", float_format="%.4f")
        if "raw" in r:
            r["raw"].rename_axis("sample").to_csv(os.path.join(d, "pathway_scores_raw" + ext), sep="\t", float_format="%.6g")
        tp = top_pathways(r, prof.keys, n_top=a.top)
        tp.to_csv(os.path.join(d, "person_top_pathways.tsv"), sep="\t", index=False, float_format="%.3f")
        pcs, var = pca(S)
        pcs.rename_axis("sample").to_csv(os.path.join(d, "pca.tsv"), sep="\t", float_format="%.4f")
        log(f"  {S.shape[1]} pathways scored for {S.shape[0]} samples")
        sec = dict(cid=cid, dir=os.path.relpath(d, out), pathways=int(S.shape[1]), pc_variance=[float(v) for v in var[:3]])
        comp, labels, color, color_name = None, None, None, ""
        if a.compare:
            g = ann[a.compare]
            ok = g.notna().values
            Sg = S.loc[ok]
            comp = compare_groups(Sg, g[ok].astype(str).values, covs.loc[ok] if covs is not None else None, a.compare_order)
            comp = comp.merge(info[["pathway", "targeted_genes", "targeting_mirnas"]], on="pathway", how="left")
            color, color_name = g.astype(str).where(g.notna()), a.compare
            lv_used = a.compare_order or sorted(g[ok].astype(str).unique())
            n_used = int(g[ok].astype(str).isin(lv_used).sum())
            sec["compare"] = dict(column=a.compare, samples=n_used, comparison=str(comp.comparison.iloc[0]),
                                  test=str(comp.test.iloc[0]), fdr_below_0_05=int((comp.fdr < 0.05).sum()))
            log(f"  groups ({a.compare}): {sec['compare']['fdr_below_0_05']} of {len(comp)} pathways differ at FDR < 0.05 "
                f"({comp.test.iloc[0]})")
        if a.correlate:
            T = ann[a.correlate]
            assoc = associate_traits(S, T, covs)
            sec["correlate"] = {t: int((assoc[(assoc.trait == t)].fdr < 0.05).sum()) for t in a.correlate}
            for t, n in sec["correlate"].items():
                log(f"  trait {t}: {n} pathways associated at FDR < 0.05")
        if a.clusters:
            labels, prof_c, ctab, cinfo = cluster(S, a.clusters)
            labels.rename_axis("sample").to_frame().to_csv(os.path.join(d, "clusters.tsv"), sep="\t")
            prof_c.rename_axis("pathway").to_csv(os.path.join(d, "cluster_profiles.tsv"), sep="\t", float_format="%.3f")
            ctab.to_csv(os.path.join(d, "cluster_summary.tsv"), sep="\t", index=False)
            sec["clusters"] = cinfo
            log(f"  clusters: k = {cinfo['k']} (silhouette {cinfo['silhouette']:.2f})")
            if a.compare:
                tab = pd.crosstab(labels, ann[a.compare].astype(str).where(ann[a.compare].notna(), "missing"))
                tab.to_csv(os.path.join(d, "clusters_by_group.tsv"), sep="\t")
                sec["clusters"]["by_group"] = tab.to_dict()
        if a.rewired and (a.compare or a.correlate):
            log(f"  specificity: {a.rewired} degree-preserving rewired target maps")
            fns = {}
            if a.compare:
                g = ann[a.compare]
                okg = g.notna().values
                lv = a.compare_order or sorted(g[okg].astype(str).unique())
                def z_groups(Sx, okg=okg, g=g, lv=lv):
                    v = compare_groups(Sx.loc[okg], g[okg].astype(str).values, covs.loc[okg] if covs is not None else None,
                                       lv).set_index("pathway")
                    eff = v["adjusted_difference"] if "adjusted_difference" in v else (v["difference"] if "difference" in v else None)
                    return pd.DataFrame({"z": signed_z(v["p"], eff), "p": v["p"]}, index=v.index)
                fns["compare"] = z_groups
            for t in a.correlate or []:
                def z_trait(Sx, t=t):
                    v = associate_traits(Sx, ann[[t]], covs).set_index("pathway")
                    return pd.DataFrame({"z": signed_z(v["p"], v["rho"]), "p": v["p"]}, index=v.index)
                fns[f"trait:{t}"] = z_trait
            spec = specificity(prof, cid, fns, a.rewired, log=log)
            if a.compare:
                sp_ = spec["compare"]
                comp = comp.merge(sp_["table"].drop(columns=["z_real_map"]), on="pathway", how="left")
                comp["map_specific"] = (comp.fdr < 0.05) & (comp.fdr_specificity < 0.05)
                sec["compare"]["specificity"] = {k: v for k, v in sp_.items() if k != "table"}
                sec["compare"]["significant_and_specific"] = int(comp.map_specific.sum())
                log(f"  groups: {sp_['real_fdr_significant']} pathways at FDR < 0.05 with the real map, {sp_['rewired_fdr_significant_mean']:.1f} "
                    f"on average with rewired maps (P = {sp_['p_global']:.3g}); {sec['compare']['significant_and_specific']} map-specific "
                    "(specificity FDR < 0.05)")
            if a.correlate:
                sec["correlate_specificity"] = {}
                parts = []
                for t in a.correlate:
                    sp_ = spec[f"trait:{t}"]
                    parts.append(sp_["table"].assign(trait=t))
                    sec["correlate_specificity"][t] = {k: v for k, v in sp_.items() if k != "table"}
                spt = pd.concat(parts)
                assoc = assoc.merge(spt.drop(columns=["z_real_map"]), on=["trait", "pathway"], how="left")
                assoc["map_specific"] = (assoc.fdr < 0.05) & (assoc.fdr_specificity < 0.05)
                sec["correlate_specific"] = {t: int(((assoc.trait == t) & assoc.map_specific).sum()) for t in a.correlate}
                for t in a.correlate:
                    v = sec["correlate_specificity"][t]
                    log(f"  trait {t}: {v['real_fdr_significant']} pathways at FDR < 0.05 with the real map, "
                        f"{v['rewired_fdr_significant_mean']:.1f} with rewired maps (P = {v['p_global']:.3g}); "
                        f"{sec['correlate_specific'][t]} map-specific")
        if comp is not None:
            comp.to_csv(os.path.join(d, "group_comparison.tsv"), sep="\t", index=False, float_format="%.5g")
            sec["compare_top"] = comp.head(10)[[c for c in ("pathway", "difference", "adjusted_difference", "auc", "p", "fdr",
                                                             "fdr_specificity") if c in comp]].to_dict("records")
        if a.correlate:
            assoc.to_csv(os.path.join(d, "trait_associations.tsv"), sep="\t", index=False, float_format="%.5g")
            sec["correlate_top"] = {t: assoc[assoc.trait == t].head(10)[[c for c in ("pathway", "rho", "p", "fdr", "fdr_specificity")
                                                                         if c in assoc]].to_dict("records") for t in a.correlate}
        info.to_csv(os.path.join(d, "pathways.tsv"), sep="\t", index=False, float_format="%.4f")
        if not a.no_figures and (len(sections) < 5 or a.figures_all):
            figures(d, S, pcs, var, color=color, color_name=color_name, comp=comp, labels=labels)
            sec["figures"] = True
        sec["ext"] = ext
        summary["configurations"][cid] = sec
        sections.append(sec)
    if len(cids) > 1:
        idx = []
        for sec in sections:
            m, al, c, w, M = parse_cid(sec["cid"])
            row = dict(configuration=sec["cid"], target_map=m, dilution=al, collection=c, gene_weight=w, scoring=M,
                       pathways=sec["pathways"], folder=sec["dir"], pc1_variance=sec["pc_variance"][0])
            if "compare" in sec:
                row["groups_fdr_significant"] = sec["compare"]["fdr_below_0_05"]
                if sec.get("compare_top"):
                    row["groups_top_pathway"] = sec["compare_top"][0]["pathway"]
                    row["groups_top_p"] = sec["compare_top"][0]["p"]
                if "specificity" in sec["compare"]:
                    row["groups_p_global_specificity"] = sec["compare"]["specificity"]["p_global"]
            for t, n_ in sec.get("correlate", {}).items():
                row[f"trait_{t}_fdr_significant"] = n_
            idx.append(row)
        pd.DataFrame(idx).to_csv(os.path.join(out, "configurations.tsv"), sep="\t", index=False, float_format="%.4g")
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, default=str)
    write_profile_report(out, summary, sections, a)
    log(f"done: {os.path.join(out, 'REPORT.md')}")
    return summary


def write_profile_report(out, summary, sections, a):
    from . import __version__
    pp = summary["preprocessing"]
    L = ["# miRBurden pathway burden profile", "",
         f"miRBurden {__version__}. {summary['samples']} samples, {summary['mirna_keys']} miRNA keys. No outcome was used: "
         "every score below is computed from the miRNA matrix and the resources alone.", "",
         "A burden score is high in a sample when the miRNAs that are abundant in that sample target many genes of the pathway. "
         f"Scores are standardized on the reference ({summary['reference']}): 0 is the reference average and the unit is one "
         "reference standard deviation.", ""]
    if len(sections) > 1:
        L += [f"{len(sections)} configurations were computed; each has its own folder under `configurations/`, and "
              "`configurations.tsv` lists them with their main results.", ""]
    for i, sec in enumerate(sections):
        if i >= 10:
            L += [f"The other {len(sections) - 10} configurations are summarised in `configurations.tsv`.", ""]
            break
        d = "" if sec["dir"] in (".", "") else sec["dir"] + "/"
        ext = sec.get("ext", ".tsv")
        L += [f"## {describe_cid(sec['cid'])}", "",
              f"Configuration `{sec['cid']}`: {sec['pathways']} pathways scored.", "",
              f"- `{d}pathway_scores{ext}`: every sample's burden score for every pathway (samples in rows)"]
        if os.path.exists(os.path.join(out, d, "pathway_scores_raw" + ext)):
            L.append(f"- `{d}pathway_scores_raw{ext}`: the unstandardized sums (miRNA abundance x pathway weight), comparable "
                     "between cohorts measured on the same platform and processed the same way")
        L += [f"- `{d}person_top_pathways.tsv`: each sample's {a.top} pathways with the highest burden"
              + (", with the miRNAs that contribute most" if parse_cid(sec["cid"])[4] in ("SUM", "ZSUM", "ZIDF") else ""),
              f"- `{d}pathways.tsv`: pathway size, targeted genes, targeting miRNAs, mean and SD of the score",
              f"- `{d}pca.tsv`: principal components of the samples' pathway profiles "
              f"(PC1 {100 * sec['pc_variance'][0]:.0f}% of variance)", ""]
        if sec.get("figures"):
            L += [f"![PCA]({d}figures/pca.png)", "", f"![Most variable pathways]({d}figures/heatmap_top_pathways.png)", ""]
        if "compare" in sec:
            c = sec["compare"]
            L += [f"### Groups: {c['column']} ({c['comparison']}, {c['samples']} samples)", "",
                  f"{c['fdr_below_0_05']} pathways differ at FDR < 0.05 ({c['test']}"
                  + (f", adjusted for {', '.join(a.adjust_for)}" if a.adjust_for else "") + "). All pathways: "
                  f"`{d}group_comparison.tsv`."]
            if "specificity" in c:
                v = c["specificity"]
                L.append(f"Specificity ({v['rewired_maps']} degree-preserving rewired target maps): {v['real_fdr_significant']} pathways "
                         f"at FDR < 0.05 with the real map against {v['rewired_fdr_significant_mean']:.1f} on average (at most "
                         f"{v['rewired_fdr_significant_max']}) with rewired maps, P = {v['p_global']:.3g}. "
                         f"{c['significant_and_specific']} of the significant pathways are map-specific (column `map_specific`: "
                         "the pathway's association on the real map deviates from its distribution over the rewired maps, specificity "
                         "FDR < 0.05 over all pathways, as in the paper): only their association depends on which genes the miRNAs target.")
            L.append("")
            if sec.get("compare_top"):
                cols = list(sec["compare_top"][0].keys())
                L += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
                for row in sec["compare_top"]:
                    L.append("| " + " | ".join(str(row[k]) if isinstance(row[k], str) else f"{row[k]:.3g}" for k in cols) + " |")
                L.append("")
            if not a.no_figures and os.path.exists(os.path.join(out, d, "figures", "group_comparison.png")):
                L += [f"![Group comparison]({d}figures/group_comparison.png)", ""]
        if "correlate" in sec:
            for t, n in sec["correlate"].items():
                L += [f"### Trait: {t}", "", f"{n} pathways associated at FDR < 0.05 (Spearman"
                      + (f", partial on {', '.join(a.adjust_for)}" if a.adjust_for else "") + f"). All: `{d}trait_associations.tsv`."]
                if "correlate_specificity" in sec:
                    v = sec["correlate_specificity"][t]
                    L.append(f"Specificity: {v['real_fdr_significant']} at FDR < 0.05 with the real map, "
                             f"{v['rewired_fdr_significant_mean']:.1f} on average with {v['rewired_maps']} rewired maps (P = {v['p_global']:.3g}); "
                             f"{sec['correlate_specific'][t]} map-specific.")
                L.append("")
                top = sec.get("correlate_top", {}).get(t, [])
                if top:
                    cols = list(top[0].keys())
                    L += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
                    for row in top:
                        L.append("| " + " | ".join(str(row[k]) if isinstance(row[k], str) else f"{row[k]:.3g}" for k in cols) + " |")
                    L.append("")
        if "clusters" in sec:
            ci = sec["clusters"]
            L += [f"### Clusters of samples", "", f"k-means on the principal components of the pathway profiles: {ci['k']} clusters "
                  f"(silhouette {ci['silhouette']:.2f}). Membership: `{d}clusters.tsv`; mean pathway scores per cluster: "
                  f"`{d}cluster_profiles.tsv`; the pathways that set each cluster apart: `{d}cluster_summary.tsv`"
                  + (f"; clusters against {a.compare}: `{d}clusters_by_group.tsv`" if a.compare else "") + ".", ""]
    L += ["## Settings of this run", "",
          f"- Input values: {pp.get('scale')}; normalization: {pp.get('normalize')}; expression filter: "
          + (f">= {pp.get('min_expression'):g} in >= {pp.get('min_samples'):.0%} of samples" if pp.get("min_expression") is not None else "none")
          + f"; {pp.get('keys')} miRNA keys",
          f"- Reference for standardization: {summary['reference']}",
          f"- Configurations: {', '.join(summary['configurations'])}",
          f"- Analyses: " + (", ".join(x for x in [f"groups by {a.compare}" if a.compare else "",
                                                     f"traits {', '.join(a.correlate)}" if a.correlate else "",
                                                     f"adjusted for {', '.join(a.adjust_for)}" if a.adjust_for else "",
                                                     f"clusters ({a.clusters})" if a.clusters else "",
                                                     f"specificity on {a.rewired} rewired maps" if a.rewired else ""] if x) or "none"),
          "", "Pathway associations are not mechanisms by themselves: in the paper, almost no pathway association inferred "
          "through miRNA targets was stronger than with rewired target maps. Use `--rewired` to check this in your data."]
    with open(os.path.join(out, "REPORT.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
