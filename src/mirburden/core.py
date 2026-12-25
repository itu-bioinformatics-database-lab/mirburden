"""Numerical core of miRBurden.

Every function here is the same computation as in the code that produced the results of the paper
(Kara & Cakmak, NAR): pathway weights, the scale transforms estimated on training people, the five
scoring rules, and ridge regression with exact closed-form leave-one-out estimates.
"""
from __future__ import annotations

import warnings

import numpy as np
import scipy.sparse as sp
from scipy.optimize import nnls

# penalty grid (multiplied by the number of training people), as in the paper
LAM = 10.0 ** np.arange(-4.0, 1.75, 0.5)
METHODS = ("SUM", "LOGSUM", "ZSUM", "ZIDF", "PLAGE")
ALPHAS = (0.0, 0.5, 1.0)
PLAGE_MAX_PATHWAYS = 1000


# ---------------------------------------------------------------------------------------------- weights
def dilute(A, alpha):
    """Down-weight miRNAs with many targets: row m of the target map is multiplied by d_m^-alpha."""
    A = sp.csr_matrix(A)
    if alpha == 0:
        return A
    deg = np.diff(A.indptr).astype(float)
    f = np.where(deg > 0, deg, 1.0) ** -float(alpha)
    return (sp.diags(f.astype(np.float32)) @ A).tocsr()


def pathway_weights(A, w, Sc, min_genes=5, min_mirnas=2):
    """W_mP = sum over genes of A_mg w_g S_Pg, and the usable pathways (>= 5 targeted genes with a non-zero
    weight and >= 2 targeting miRNAs). A: miRNAs x genes, w: genes, Sc: pathways x genes."""
    A = sp.csr_matrix(A)
    Sw = sp.csr_matrix(Sc).multiply(np.asarray(w, float)[None, :]).tocsr()
    W = np.asarray((A @ Sw.T).todense(), float)
    tg = np.asarray((A > 0).sum(0)).ravel() > 0
    ncon = np.asarray(sp.csr_matrix(Sc) @ (tg & (np.asarray(w) != 0)).astype(float)).ravel()
    ok = (ncon >= min_genes) & ((W > 0).sum(0) >= min_mirnas)
    return W, ok


def zidf_weights(A, Sc_ok, Wm):
    """ZIDF: c_mP x log2(1 + enrichment of pathway P among the targets of miRNA m)."""
    Ab = (sp.csr_matrix(A) > 0).astype(np.float32)
    tm = np.asarray(Ab.sum(1)).ravel()
    N = max(int((np.asarray(Ab.sum(0)).ravel() > 0).sum()), 1)
    size = np.asarray(Sc_ok.sum(1)).ravel()
    frac = np.asarray((Ab @ Sc_ok.T).todense()) / np.where(size > 0, size, 1)[None, :]
    enr = frac / np.where(tm > 0, tm / N, 1)[:, None]
    return Wm * np.log2(1 + enr)


# ---------------------------------------------------------------------------------------------- transforms
def fit_scale(S):
    """asinh with the training scale, then z with training mean and sd (estimated on S only)."""
    s = np.median(np.abs(S), axis=0)
    s = np.where(s > 0, s, np.abs(S).mean(0) + 1e-12)
    a = np.arcsinh(S / s)
    mu, sd = a.mean(0), a.std(0)
    sd = np.where(sd > 1e-12, sd, np.inf)
    return s, mu, sd


def apply_scale(S, par):
    s, mu, sd = par
    return (np.arcsinh(S / s) - mu) / sd


def fit_z(M):
    mu, sd = M.mean(0), M.std(0)
    return mu, np.where(sd > 1e-12, sd, np.inf)


def apply_z(M, par):
    return (M - par[0]) / par[1]


def sum_scores(X, Wm):
    S = X @ Wm
    good = S.std(0) > 1e-12 * np.maximum(np.abs(S).mean(0), 1e-300)
    return S, good


def logsum_load(X, A):
    """Target load of every gene: U_ig = sum_m x_im A_mg."""
    return np.asarray((sp.csr_matrix(A).T @ X.T).T, dtype=np.float32)


def logsum_median(Ut):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # genes without any load in the training people
        med = np.nanmedian(np.where(Ut > 0, Ut, np.nan), axis=0)
    return np.where(np.isfinite(med) & (med > 0), med, 1.0).astype(np.float32)


def logsum_apply(U, med):
    return np.log1p(np.clip(U, 0, None) / med)


def plage_fit(Zt, Wm, iters=60):
    """PLAGE on the training people: first principal component of the standardized targeting miRNAs of each
    pathway, each miRNA scaled by sign(c_mP) sqrt|c_mP|, by block power iteration; sign set to agree with ZSUM.
    Returns the loading matrix (miRNAs x pathways) and the z parameters of the component scores."""
    n = Zt.shape[0]
    C = (Zt.T @ Zt) / n
    Wm = np.asarray(Wm, float)
    D = np.sign(Wm) * np.sqrt(np.abs(Wm))
    V = np.abs(D)
    V /= np.where(np.linalg.norm(V, axis=0) > 0, np.linalg.norm(V, axis=0), 1)[None, :]
    for _ in range(iters):
        V = D * (C @ (D * V))
        nv = np.linalg.norm(V, axis=0)
        V /= np.where(nv > 0, nv, 1)[None, :]
    Uload = D * V
    a = Zt @ Uload
    ref = Zt @ Wm
    sgn = np.sign(((a - a.mean(0)) * (ref - ref.mean(0))).sum(0))
    sgn[sgn == 0] = 1
    Uload = Uload * sgn
    z = fit_z(Zt @ Uload)
    return Uload, z


# ---------------------------------------------------------------------------------------------- ridge
def ridge_select(E, y, n):
    """Penalty with the smallest leave-one-out error (closed form); returns (error, lambda, LOO predictions)."""
    best = (np.inf, None, None)
    for lam in LAM * n:
        g = 1.0 / (E["d"] + lam) if E["primal"] else E["d"] / (E["d"] + lam)
        fit = E["U"] @ (g * E["c"])
        h = E["U2"] @ g + 1.0 / n
        r = (y - fit) / np.clip(1.0 - h, 1e-6, None)
        e = float(r @ r)
        if e < best[0]:
            best = (e, lam, y - r)
    return best


def ridge_blocks(tr, te, y, grid=None, return_coef=False):
    """Ridge on the weighted concatenation of feature blocks (each block divided by sqrt of its width); block
    weights and penalty chosen by exact leave-one-out error in the training people only.
    tr, te: lists of (n x p_b) arrays, columns standardized on the training people.
    Returns (test predictions, info) with info = weights, lam, loo (LOO predictions), press."""
    y = np.asarray(y, float)
    ym = y.mean()
    yc = y - ym
    n = len(y)
    tr = [np.asarray(b, float) / np.sqrt(max(b.shape[1], 1)) for b in tr]
    te = [np.asarray(b, float) / np.sqrt(max(b.shape[1], 1)) for b in te]
    grid = grid or [(1.0,) * len(tr)]
    nb = len(tr)
    wid = [b.shape[1] for b in tr]
    st = np.concatenate([[0], np.cumsum(wid)])
    primal = st[-1] <= n
    if primal:
        A = np.hstack(tr)
        G = A.T @ A
    else:
        Kb = [b @ b.T for b in tr]
    best = None
    for ws in grid:
        use = [i for i in range(nb) if ws[i] > 0]
        if primal:
            ix = np.concatenate([np.arange(st[i], st[i + 1]) for i in use])
            w = np.sqrt(np.concatenate([np.full(wid[i], ws[i]) for i in use]))
            d, V = np.linalg.eigh(G[np.ix_(ix, ix)] * w[:, None] * w[None, :])
            U = A[:, ix] @ (w[:, None] * V)
        else:
            K = Kb[use[0]] * ws[use[0]]
            for i in use[1:]:
                K = K + Kb[i] * ws[i]
            d, V = np.linalg.eigh(K)
            U, ix, w = V, None, None
        d = np.clip(d, 0, None)
        E = dict(primal=primal, d=d, U=U, U2=U ** 2, c=U.T @ yc)
        e, lam, loo = ridge_select(E, yc, n)
        if best is None or e < best[0] - 1e-12:
            best = (e, lam, loo, ws, V, d, E["c"], use, ix, w)
    e, lam, loo, ws, V, d, c, use, ix, w = best
    co = V @ (c / (d + lam))
    if primal:
        pred = np.hstack(te)[:, ix] @ (w * co) if len(te) and te[0].shape[0] else np.zeros(0)
        beta_scaled = np.zeros(st[-1])
        beta_scaled[ix] = w * co
    else:
        pred = sum(ws[i] * (te[i] @ (tr[i].T @ co)) for i in use) if te[0].shape[0] else np.zeros(0)
        beta_scaled = np.concatenate([(ws[i] * (tr[i].T @ co)) if i in use else np.zeros(wid[i]) for i in range(nb)])
    info = dict(weights=ws, lam=lam, loo=ym + loo, press=e)
    if return_coef:
        # coefficients on the original (unscaled) block columns: prediction = intercept + sum_b X_b @ beta_b
        scale = np.concatenate([np.full(wid[i], 1.0 / np.sqrt(max(wid[i], 1))) for i in range(nb)])
        info["coef"] = beta_scaled * scale
        info["intercept"] = float(ym)
    return ym + pred, info


def nnls_stack(Ztr, ytr, Zte):
    """Non-negative least squares of the centred outcome on centred leave-one-out predictions."""
    ym, zm = ytr.mean(), Ztr.mean(0)
    try:
        w, _ = nnls(Ztr - zm, ytr - ym, maxiter=50 * Ztr.shape[1])
    except Exception:  # noqa: BLE001
        w = np.zeros(Ztr.shape[1])
    if not np.isfinite(w).all() or w.sum() <= 0:
        j = int(np.argmin(((Ztr - ytr[:, None]) ** 2).sum(0)))
        w = np.zeros(Ztr.shape[1])
        w[j] = 1.0
    return ym + (Zte - zm) @ w, w, float(ym), zm
