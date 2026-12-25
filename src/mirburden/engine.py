"""The miRBurden algorithm on one cohort.

For every configuration (target map x dilution x gene-set collection x gene weight x scoring rule) and every
training fold, pathway burden scores are computed with scales estimated on the training people, a ridge model is
fitted with exact closed-form leave-one-out (LOO) estimates, and the held-out people are predicted. Inside each
training fold, the configuration with the lowest LOO error is the selected formula and the 200 best are stacked by
non-negative least squares on their LOO predictions (the miRBurden ensemble). Held-out people are used for nothing
but the final prediction. The same steps on all people give the final model that scores new people.
"""
from __future__ import annotations

import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import core
from .data import sets_matrix, target_matrix
from .stats import metric

K = 10
TOP_LIBRARY = 200
HYBRID = "miRBurden hybrid (pathways + miRNAs)"
HYBRID_C = "miRBurden hybrid + covariates"
W_CL = [(1.0, 0.3), (1.0, 1.0), (1.0, 3.0), (1.0, 10.0)]   # block weights of covariates vs miRNA features (paper)
# Scope of a run. The target maps, collections and gene weights are those in the resources folder (or chosen with
# --maps, --collections, --weights); a preset sets the dilutions, the scoring rules and the number of repeated
# cross-validations (each with a different random split into folds).
PRESETS = {
    "quick": dict(alphas=(0.0, 1.0), methods=("SUM", "LOGSUM", "ZSUM"), repeats=1,
                  about="2 dilutions x 3 scoring rules, one cross-validation: a first look"),
    "standard": dict(alphas=core.ALPHAS, methods=core.METHODS, repeats=1,
                     about="3 dilutions x 5 scoring rules, one cross-validation: the configuration space of the paper"),
    "thorough": dict(alphas=core.ALPHAS, methods=core.METHODS, repeats=5,
                     about="the paper's configuration space, cross-validation repeated on 5 different fold splits: "
                           "accuracy with its spread over splits"),
}
PRESET_ALIASES = {"fast": "quick", "full": "thorough"}


def preset_of(name):
    name = PRESET_ALIASES.get(name, name)
    if name not in PRESETS:
        raise SystemExit(f"unknown preset '{name}' (quick, standard or thorough)")
    return name, PRESETS[name]
_S = {}


# ---------------------------------------------------------------------------------------------- folds
def make_folds(y, kind, groups, seed, k=K):
    """k folds (10 in the paper), stratified by outcome, every sample of a person in one fold."""
    from sklearn.model_selection import StratifiedGroupKFold
    groups = np.asarray(groups).astype(str)
    f = np.full(len(y), -1)
    if kind == "binary":
        sg = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=int(seed % (2 ** 31)))
        for i, (_, te) in enumerate(sg.split(np.zeros(len(y)), np.asarray(y).astype(int), groups)):
            f[te] = i
    else:
        rng = np.random.default_rng(seed)
        gm = pd.Series(np.asarray(y, float)).groupby(groups).mean()
        order = gm.index[np.argsort(gm.values + rng.normal(0, 1e-9, len(gm)), kind="mergesort")]
        lab = np.concatenate([rng.permutation(k) for _ in range(int(np.ceil(len(order) / k)))])[: len(order)]
        mp_ = dict(zip(order, lab))
        f = np.array([mp_[g] for g in groups])
    chk = pd.Series(f).groupby(groups).nunique()
    if (chk > 1).any() or (f < 0).any():
        raise RuntimeError("fold split puts one person in two folds")
    return f


def usable(kind, y, tr, te):
    return te.any() and (kind != "binary" or (len(np.unique(y[tr])) == 2 and len(np.unique(y[te])) == 2))


# ---------------------------------------------------------------------------------------------- configurations
def cid_of(m, alpha, coll, w, M):
    return f"{m}@{alpha:g}|{coll}|{w}|{M}"


def parse_cid(c):
    a, coll, w, M = c.split("|")
    m, alpha = a.rsplit("@", 1)
    return m, float(alpha), coll, w, M


def config_parts(A, Sc, w, M):
    """Weights of one configuration on the cohort's miRNAs, or None if fewer than 5 pathways are usable."""
    Wm, ok = core.pathway_weights(A, w, Sc)
    if ok.sum() < 5:
        return None
    cols = np.where(ok)[0]
    Sc_ok = Sc[cols]
    Wm = Wm[:, cols]
    return dict(Wm=Wm.astype(np.float32), cols=cols,
                Wz=core.zidf_weights(A, Sc_ok, Wm).astype(np.float32) if M == "ZIDF" else None,
                Sw=sp.csr_matrix(Sc_ok.multiply(np.asarray(w, np.float32)[None, :])) if M == "LOGSUM" else None, A=A)


def fit_features(M, P, X, L, tr, te, good=None):
    """Pathway features of training and test people and the parameters that reproduce them on new people."""
    if M == "SUM":
        S = X @ P["Wm"][:, good]
        a, b = S[tr], S[te]
        par = core.fit_scale(a)
        return core.apply_scale(a, par), core.apply_scale(b, par), dict(good=good, scale=par)
    if M == "LOGSUM":
        U = core.logsum_load(X, P["A"])
        med = core.logsum_median(U[tr])
        LUt, LUe = core.logsum_apply(U[tr], med), core.logsum_apply(U[te], med)
        a, b = np.asarray((P["Sw"] @ LUt.T).T), np.asarray((P["Sw"] @ LUe.T).T)
        z = core.fit_z(a)
        return core.apply_z(a, z), core.apply_z(b, z), dict(med=med, z=z)
    zL = core.fit_z(L[tr])
    Zt, Ze = core.apply_z(L[tr], zL), core.apply_z(L[te], zL)
    if M in ("ZSUM", "ZIDF"):
        Wx = P["Wm"] if M == "ZSUM" else P["Wz"]
        a, b = Zt @ Wx, Ze @ Wx
        par = core.fit_scale(a)
        return core.apply_scale(a, par), core.apply_scale(b, par), dict(zL=zL, scale=par)
    if M == "PLAGE":
        Uload, z = core.plage_fit(Zt, P["Wm"])
        return core.apply_z(Zt @ Uload, z), core.apply_z(Ze @ Uload, z), dict(zL=zL, Uload=Uload.astype(np.float32), z=z)
    raise ValueError(M)


def apply_features(M, P, par, X, L):
    """Features of new people from stored parameters (no refitting)."""
    if M == "SUM":
        return core.apply_scale(X @ P["Wm"][:, par["good"]], par["scale"])
    if M == "LOGSUM":
        U = core.logsum_load(X, P["A"])
        return core.apply_z(np.asarray((P["Sw"] @ core.logsum_apply(U, par["med"]).T).T), par["z"])
    Z = core.apply_z(L, par["zL"])
    if M in ("ZSUM", "ZIDF"):
        return core.apply_scale(Z @ (P["Wm"] if M == "ZSUM" else P["Wz"]), par["scale"])
    return core.apply_z(Z @ par["Uload"], par["z"])


def ensemble_contributions(ens, X, L):
    """Exact additive pathway decomposition of the ensemble risk.

    The ensemble risk is y_mean + sum_m w_m (b_m + F_m c_m - loo_mean_m). Each member is a ridge model on its pathway
    scores F_m, so the risk splits into one term w_m c_mj F_mij per member m and pathway j plus a constant. Terms of the
    same pathway (same collection and name) are summed over members. Returns (contributions, constant): the rows of
    contributions plus the constant reproduce each sample's ensemble risk.
    """
    cols, const = {}, float(ens["y_mean"])
    for m in ens["members"]:
        F = apply_features(m["M"], m["parts"], m["par"], X, L)
        coll = parse_cid(m["cid"])[2]
        T = m["weight"] * F * m["coef"][None, :]
        for j, name in enumerate(m["pathways"]):
            key = f"{coll}: {name}"
            cols[key] = cols.get(key, 0.0) + T[:, j]
        const += m["weight"] * (m["intercept"] - m["loo_mean"])
    D = pd.DataFrame(cols)
    if len(D.columns):
        D = D[D.abs().mean().sort_values(ascending=False).index]
    return D, const


def _init(state, single_thread=False):
    _S.clear()
    _S.update(state)
    if single_thread:                       # one BLAS thread per worker process: no oversubscription
        try:
            from threadpoolctl import threadpool_limits
            _S["_limits"] = threadpool_limits(1)
        except Exception:  # noqa: BLE001
            pass


def grid_job(args):
    """Every gene weight x scoring rule of one target map, dilution and collection: out-of-fold predictions, LOO
    predictions and errors in every training fold, and the LOO error on all people (for the final model)."""
    m, alpha, coll = args
    X, L, y, folds, kind = _S["X"], _S["L"], _S["y"], _S["folds"], _S["kind"]
    K = _S["K"]
    n = len(y)
    A = core.dilute(_S["maps"][m], alpha)
    Sc = _S["colls"][coll]
    methods = [M for M in _S["methods"] if M != "PLAGE" or Sc.shape[0] <= core.PLAGE_MAX_PATHWAYS]
    fl = [(k, folds != k, folds == k) for k in range(K) if usable(kind, y, folds != k, folds == k)]
    allp = np.ones(n, bool)
    out = {}
    for wname, w in _S["weights"].items():
        P0 = config_parts(A, Sc, w, "ZIDF" if "ZIDF" in methods else "SUM")
        if P0 is None:
            continue
        if "LOGSUM" in methods:
            P0["Sw"] = sp.csr_matrix(Sc[P0["cols"]].multiply(np.asarray(w, np.float32)[None, :]))
        _, good = core.sum_scores(X, P0["Wm"])
        for M in methods:
            if M == "SUM" and good.sum() < 5:
                continue
            q = cid_of(m, alpha, coll, wname, M)
            o = dict(mse=np.full(K, np.nan), oof=np.full(n, np.nan, np.float32), loo=np.full((n, K), np.nan, np.float32),
                     lam=np.full(K, np.nan), npw=int(good.sum() if M == "SUM" else len(P0["cols"])))
            try:
                for k, tr, te in fl:
                    a, b, _ = fit_features(M, P0, X, L, tr, te, good)
                    pr, inf = core.ridge_blocks([a], [b], y[tr])
                    o["oof"][te] = pr
                    o["loo"][tr, k] = inf["loo"]
                    o["mse"][k] = inf["press"] / tr.sum()
                    o["lam"][k] = inf["lam"]
                a, _, _ = fit_features(M, P0, X, L, allp, ~allp, good)
                _, inf = core.ridge_blocks([a], [a[:0]], y)
                o["full_press"] = inf["press"] / n
                o["full_loo"] = inf["loo"].astype(np.float32)
            except np.linalg.LinAlgError:
                continue
            o["metric"] = metric(y, o["oof"], kind)
            out[q] = o
    return out


# ---------------------------------------------------------------------------------------------- the study of one cohort
class Analysis:
    def __init__(self, cohort, resources, preset="standard", seed=1, workers=1, top_library=TOP_LIBRARY, log=print,
                 folds=K, dilutions=None, methods=None):
        self.c, self.r, self.log = cohort, resources, log
        self.seed, self.workers, self.top = seed, max(1, int(workers)), int(top_library)
        self.preset, P = preset_of(preset)
        self.alphas = tuple(float(a) for a in dilutions) if dilutions else tuple(P["alphas"])
        self.methods = tuple(m.upper() for m in methods) if methods else tuple(P["methods"])
        bad = [m for m in self.methods if m not in core.METHODS]
        if bad:
            raise SystemExit(f"unknown scoring rule(s) {bad} (choose from {', '.join(core.METHODS)})")
        if any(not 0.0 <= a <= 1.0 for a in self.alphas):
            raise SystemExit("dilutions must lie between 0 and 1")
        self.K = int(folds)
        if self.K < 3:
            raise SystemExit("at least 3 folds are needed")
        if cohort.kind == "binary" and min(cohort.y.sum(), len(cohort.y) - cohort.y.sum()) < self.K:
            raise SystemExit(f"fewer samples in one outcome group than folds ({self.K}); use fewer --folds")
        self.folds = make_folds(cohort.y, cohort.kind, cohort.groups, seed, self.K)
        t0 = time.time()
        self.maps = {}
        for name, pairs in resources.maps.items():
            A = target_matrix(pairs, cohort.canon, cohort.keys, resources.genes)
            if A.nnz >= 200 and (np.diff(A.indptr) > 0).sum() >= 10:
                self.maps[name] = A
            else:
                log(f"  target map {name}: only {A.nnz} links to the measured miRNAs; not used")
        if not self.maps:
            raise SystemExit("no target map reaches the measured miRNAs (check the miRNA names and the target files)")
        self.colls = {c: sets_matrix(rows, resources.genes) for c, rows in resources.collections.items()}
        self.coll_names = {c: [n for n, _ in rows] for c, rows in resources.collections.items()}
        matched = {nm: int((np.diff(A.indptr) > 0).sum()) for nm, A in self.maps.items()}
        log("miRNA keys with targets: " + ", ".join(f"{k} {v}/{len(cohort.keys)}" for k, v in matched.items())
            + f" ({time.time() - t0:.1f} s)")
        self.jobs = [(m, a, coll) for m in self.maps for a in self.alphas for coll in self.colls]

    # ------------------------------------------------------------------------------------------ grid
    def run_grid(self):
        c = self.c
        state = dict(X=c.X, L=c.L, y=c.y, folds=self.folds, kind=c.kind, maps=self.maps, colls=self.colls,
                     weights=self.r.weights, methods=self.methods, K=self.K)
        n_cfg = len(self.jobs) * len(self.r.weights) * len(self.methods)
        self.log(f"configuration search: up to {n_cfg} configurations ({len(self.maps)} target maps x {len(self.alphas)} dilutions x "
                 f"{len(self.colls)} collections x {len(self.r.weights)} gene weights x {len(self.methods)} scoring rules), "
                 f"{self.K} folds + all samples, seed {self.seed}, {self.workers} worker(s)")
        t0 = time.time()
        G = {}
        if self.workers == 1:
            _init(state)
            for i, j in enumerate(self.jobs, 1):
                G.update(grid_job(j))
                self._progress(i, t0)
        else:
            with ProcessPoolExecutor(self.workers, initializer=_init, initargs=(state, True)) as ex:
                for i, res in enumerate(ex.map(grid_job, self.jobs), 1):
                    G.update(res)
                    self._progress(i, t0)
        self.G = {q: o for q, o in G.items() if np.isfinite(o["mse"]).any()}
        self.log(f"  {len(self.G)} configurations evaluated in {(time.time() - t0) / 60:.1f} min")
        if not self.G:
            raise SystemExit("no configuration could be evaluated")

    def estimate_minutes(self):
        """Run time of the configuration search, from timing one fold of every collection x scoring rule (first target
        map, dilution and gene weight) on one core, scaled to the whole search and divided among the workers."""
        c, y = self.c, self.c.y
        k = next((k for k in range(self.K) if usable(c.kind, y, self.folds != k, self.folds == k)), 0)
        tr, te = self.folds != k, self.folds == k
        m0 = next(iter(self.maps))
        w0 = next(iter(self.r.weights.values()))
        try:
            from threadpoolctl import threadpool_limits
            lim = threadpool_limits(1)
        except Exception:  # noqa: BLE001
            lim = None
        total = 0.0
        try:
            for coll, Sc in self.colls.items():
                methods = [M for M in self.methods if M != "PLAGE" or Sc.shape[0] <= core.PLAGE_MAX_PATHWAYS]
                t0 = time.time()
                P0 = config_parts(core.dilute(self.maps[m0], self.alphas[0]), Sc, w0, "ZIDF" if "ZIDF" in methods else "SUM")
                if P0 is None:
                    continue
                if "LOGSUM" in methods:
                    P0["Sw"] = sp.csr_matrix(Sc[P0["cols"]].multiply(np.asarray(w0, np.float32)[None, :]))
                _, good = core.sum_scores(c.X, P0["Wm"])
                setup = time.time() - t0
                for M in methods:
                    t1 = time.time()
                    a, b, _ = fit_features(M, P0, c.X, c.L, tr, te, good)
                    core.ridge_blocks([a], [b], y[tr])
                    total += (time.time() - t1) * (self.K + 1)
                total += setup
        finally:
            if lim is not None:
                lim.restore_original_limits()
        units = len(self.maps) * len(self.alphas) * len(self.r.weights)
        return 1.7 * total * units / self.workers / 60.0  # calibrated on real cohorts (process start-up, memory traffic)

    def _progress(self, i, t0):
        n = len(self.jobs)
        if i == n or i % max(1, n // 10) == 0:
            el = time.time() - t0
            self.log(f"  {i}/{n} groups of configurations, {el / 60:.1f} min elapsed, about {el / i * (n - i) / 60:.1f} min left")

    # ------------------------------------------------------------------------------------------ algorithm
    def reference_blocks(self, tr, te):
        z = core.fit_z(self.c.L[tr])
        return core.apply_z(self.c.L[tr], z), core.apply_z(self.c.L[te], z)

    def clin_block(self, tr, te):
        C = self.c.C
        med = np.nanmedian(C[tr], axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        Ct = np.where(np.isnan(C[tr]), med, C[tr])
        Ce = np.where(np.isnan(C[te]), med, C[te])
        mu, sd = Ct.mean(0), Ct.std(0)
        sd = np.where(sd > 0, sd, 1.0)
        return (Ct - mu) / sd, (Ce - mu) / sd, dict(med=med, mu=mu, sd=sd)

    def run_algorithm(self):
        c, G, y, f = self.c, self.G, self.c.y, self.folds
        n, hasc = len(y), c.C is not None
        lib = sorted(G)
        K = self.K
        names = ["miRBurden ensemble", "miRBurden selected formula", "miRBurden top-10 average", "miRNA ridge", HYBRID]
        if hasc:
            names += ["Covariates only", "miRNA ridge + covariates", "miRBurden selected formula + covariates",
                      "miRBurden ensemble + covariates", HYBRID_C]
        P = {k: np.full(n, np.nan) for k in names}
        self.choice, self.stack_w, self.clin_share, self.hybrid_share = [None] * K, {}, [], []
        for k in range(K):
            tr, te = f != k, f == k
            if not usable(c.kind, y, tr, te):
                continue
            cp = [q for q in lib if np.isfinite(G[q]["mse"][k]) and np.isfinite(G[q]["oof"][te]).all()
                  and np.isfinite(G[q]["loo"][tr, k]).all()]
            cp = sorted(cp, key=lambda z: G[z]["mse"][k])
            a, b = self.reference_blocks(tr, te)
            prr, infr = core.ridge_blocks([a], [b], y[tr])
            P["miRNA ridge"][te] = prr
            if not cp:
                continue
            self.choice[k] = cp[0]
            P["miRBurden selected formula"][te] = G[cp[0]]["oof"][te]
            P["miRBurden top-10 average"][te] = np.mean([G[q]["oof"][te] for q in cp[:10]], axis=0)
            top = cp[: self.top]
            Ztr = np.column_stack([G[q]["loo"][tr, k] for q in top]).astype(float)
            Zte = np.column_stack([G[q]["oof"][te] for q in top]).astype(float)
            pr, w, _, _ = core.nnls_stack(Ztr, y[tr], Zte)
            P["miRBurden ensemble"][te] = pr
            for q, v in zip(top, w):
                if v > 0:
                    self.stack_w[q] = self.stack_w.get(q, 0.0) + float(v / w.sum()) / K
            # hybrid: miRNA ridge joins the stacked library of configurations
            prh, wh, _, _ = core.nnls_stack(np.column_stack([Ztr, infr["loo"]]), y[tr], np.column_stack([Zte, prr]))
            P[HYBRID][te] = prh
            self.hybrid_share.append(float(wh[-1] / wh.sum()) if wh.sum() > 0 else np.nan)
            if hasc:
                ct, ce, _ = self.clin_block(tr, te)
                prc, infc = core.ridge_blocks([ct], [ce], y[tr])
                P["Covariates only"][te] = prc
                P["miRNA ridge + covariates"][te] = core.ridge_blocks([a, ct], [b, ce], y[tr], W_CL)[0]
                m, alpha, coll, wn, M = parse_cid(cp[0])
                P0 = config_parts(core.dilute(self.maps[m], alpha), self.colls[coll], self.r.weights[wn], M)
                if M == "LOGSUM":
                    P0["Sw"] = sp.csr_matrix(self.colls[coll][P0["cols"]].multiply(np.asarray(self.r.weights[wn], np.float32)[None, :]))
                _, good = core.sum_scores(c.X, P0["Wm"])
                fa, fb, _ = fit_features(M, P0, c.X, c.L, tr, te, good)
                P["miRBurden selected formula + covariates"][te] = core.ridge_blocks([fa, ct], [fb, ce], y[tr], W_CL)[0]
                Ztr2 = np.column_stack([Ztr, infc["loo"]])
                Zte2 = np.column_stack([Zte, prc])
                pr2, w2, _, _ = core.nnls_stack(Ztr2, y[tr], Zte2)
                P["miRBurden ensemble + covariates"][te] = pr2
                self.clin_share.append(float(w2[-1] / w2.sum()) if w2.sum() > 0 else np.nan)
                pr3, _, _, _ = core.nnls_stack(np.column_stack([Ztr, infr["loo"], infc["loo"]]), y[tr],
                                               np.column_stack([Zte, prr, prc]))
                P[HYBRID_C][te] = pr3
        best = max(lib, key=lambda q: G[q]["metric"] if np.isfinite(G[q]["metric"]) else -9)
        P["miRBurden best formula (after the fact, optimistic)"] = G[best]["oof"].astype(float)
        self.best_after = best
        self.P = P
        sel = [q for q in self.choice if q]
        cnt = Counter(sel)
        top_n = max(cnt.values())
        tied = [q for q, v in cnt.items() if v == top_n]
        self.formula = min(tied, key=lambda q: np.nanmean(G[q]["mse"]))
        self.log(f"formula selected most often across the training folds ({top_n}/{len(sel)}): {self.formula}")
        return P

    # ------------------------------------------------------------------------------------------ final model
    def fit_member(self, q, X, L, y):
        m, alpha, coll, wn, M = parse_cid(q)
        A = core.dilute(self.maps[m], alpha)
        P0 = config_parts(A, self.colls[coll], self.r.weights[wn], M)
        if M == "LOGSUM":
            P0["Sw"] = sp.csr_matrix(self.colls[coll][P0["cols"]].multiply(np.asarray(self.r.weights[wn], np.float32)[None, :]))
        _, good = core.sum_scores(X, P0["Wm"])
        allp = np.ones(len(y), bool)
        a, _, par = fit_features(M, P0, X, L, allp, ~allp, good)
        _, inf = core.ridge_blocks([a], [a[:0]], y, return_coef=True)
        keep = dict(Wm=P0["Wm"], Wz=P0["Wz"], Sw=P0["Sw"], A=A if M == "LOGSUM" else None, cols=P0["cols"])
        names = [self.coll_names[coll][i] for i in (P0["cols"][good] if M == "SUM" else P0["cols"])]
        return dict(cid=q, M=M, parts=keep, par=par, coef=inf["coef"], intercept=inf["intercept"], lam=inf["lam"],
                    pathways=names, features=a)

    def _stack_final(self, lib, Z, y, members, extra_cols, blocks):
        """NNLS stack of the configuration library plus extra models (their LOO predictions in extra_cols)."""
        c = self.c
        Zx = np.column_stack([Z] + extra_cols)
        _, w, ym, zm = core.nnls_stack(Zx, y, Zx[:1])
        nl = len(lib)
        mem = []
        for i, q in enumerate(lib):
            if w[i] > 0:
                mm = next((x for x in members if x["cid"] == q), None)
                if mm is None:
                    mm = self.fit_member(q, c.X, c.L, y)
                    mm.pop("features")
                mem.append(dict(mm, weight=float(w[i]), loo_mean=float(zm[i])))
        out = dict(members=mem, y_mean=ym)
        for j, (name, blk) in enumerate(blocks):
            out[name] = dict(blk, weight=float(w[nl + j]), loo_mean=float(zm[nl + j]))
        return out

    def fit_final(self):
        c, G, y = self.c, self.G, self.c.y
        lib = sorted((q for q in G if np.isfinite(G[q].get("full_press", np.nan))), key=lambda q: G[q]["full_press"])[: self.top]
        Z = np.column_stack([G[q]["full_loo"] for q in lib]).astype(float)
        _, w, ym, zm = core.nnls_stack(Z, y, Z[:1])
        members = []
        for q, v in zip(lib, w):
            if v > 0:
                mm = self.fit_member(q, c.X, c.L, y)
                mm.pop("features")
                mm["weight"] = float(v)
                mm["loo_mean"] = float(zm[lib.index(q)])
                members.append(mm)
        final = dict(ensemble=dict(members=members, y_mean=ym))
        if c.C is not None:
            allp = np.ones(len(y), bool)
            ct, _, cpar = self.clin_block(allp, ~allp)
            _, infc = core.ridge_blocks([ct], [ct[:0]], y, return_coef=True)
            Z2 = np.column_stack([Z, infc["loo"]])
            _, w2, ym2, zm2 = core.nnls_stack(Z2, y, Z2[:1])
            mem2 = []
            for q, v, mu in zip(lib, w2[:-1], zm2[:-1]):
                if v > 0:
                    mm = next((x for x in members if x["cid"] == q), None)
                    if mm is None:
                        mm = self.fit_member(q, c.X, c.L, y)
                        mm.pop("features")
                    mem2.append(dict(mm, weight=float(v), loo_mean=float(mu)))
            final["ensemble_covariates"] = dict(members=mem2, y_mean=ym2, clinical=dict(par=cpar, coef=infc["coef"],
                                                intercept=infc["intercept"], weight=float(w2[-1]), loo_mean=float(zm2[-1]),
                                                names=c.cnames))
        # hybrid: the same library stacked with miRNA ridge (and the covariates)
        zr = core.fit_z(c.L)
        _, infr = core.ridge_blocks([core.apply_z(c.L, zr)], [c.L[:0]], y, return_coef=True)
        mirna = dict(zL=zr, coef=infr["coef"], intercept=infr["intercept"])
        final["hybrid"] = self._stack_final(lib, Z, y, members, [infr["loo"]], [("mirna", mirna)])
        if c.C is not None:
            cl = final["ensemble_covariates"]["clinical"]
            clin = dict(par=cl["par"], coef=cl["coef"], intercept=cl["intercept"], names=c.cnames)
            final["hybrid_covariates"] = self._stack_final(lib, Z, y, members, [infr["loo"], infc["loo"]],
                                                           [("mirna", mirna), ("clinical", clin)])
        fm = self.fit_member(self.formula, c.X, c.L, y)
        self.formula_scores = pd.DataFrame(fm.pop("features"), index=c.samples, columns=fm["pathways"])
        final["formula"] = fm
        bm = self.fit_member(self.best_after, c.X, c.L, y)
        self.best_scores = pd.DataFrame(bm.pop("features"), index=c.samples, columns=bm["pathways"])
        final["best_formula"] = bm
        self.ensemble_contrib = ensemble_contributions(final["ensemble"], c.X, c.L)
        self.final = final
        self.log(f"final model: ensemble of {len(members)} configurations with non-zero weight (fitted on all {len(y)} samples)")
        return final
