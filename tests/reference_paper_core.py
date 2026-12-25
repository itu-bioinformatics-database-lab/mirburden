"""Verbatim copy of the functions of the paper's analysis code (mirb16_core.py and mirburden18.py of the
miRBurden study repository) that the tool re-implements. Used only by test_paper_equivalence.py to show that the
tool computes exactly what the paper computed."""
import numpy as np
import scipy.sparse as sp
from scipy.optimize import nnls


LAM = 10.0 ** np.arange(-4.0, 1.75, 0.5)


def pathway_weights(A, w, Sc, min_genes=5, min_mirnas=2):
    """W_mP = sum over genes of A_mg w_g S_Pg and the usable pathways (rule of runs 9-15: >= 5 targeted genes with a weight,
    >= 2 miRNAs). A: csr keys x genes (>= 0), w >= 0, Sc: csr pathways x genes."""
    A = sp.csr_matrix(A)
    Sw = sp.csr_matrix(Sc).multiply(np.asarray(w, float)[None, :]).tocsr()
    W = np.asarray((A @ Sw.T).todense(), float)
    tg = np.asarray((A > 0).sum(0)).ravel() > 0
    ncon = np.asarray(sp.csr_matrix(Sc) @ (tg & (np.asarray(w) != 0)).astype(float)).ravel()
    ok = (ncon >= min_genes) & ((W > 0).sum(0) >= min_mirnas)
    return W, ok


def fit_scale(S):
    """Transform of runs 9-15 (asinh with the training scale, z with training mean / sd), estimated on S only."""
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


def ridge_select(E, y, n):
    """Penalty with the smallest leave-one-out error (closed form); returns (error, lambda, leave-one-out predictions)."""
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


def ridge_blocks(tr, te, y, grid=None):
    """Ridge on the weighted concatenation of feature blocks (each block divided by sqrt of its width, so blocks have equal
    total variance); block weights and penalty chosen by leave-one-out error in the training people only.
    tr, te: lists of (n x p_b) arrays, columns standardised on the training people. -> (test prediction, info)"""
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
    primal = st[-1] <= n                       # one Gram matrix for the whole grid of block weights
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
        pred = np.hstack(te)[:, ix] @ (w * co)
    else:
        pred = sum(ws[i] * (te[i] @ (tr[i].T @ co)) for i in use)
    return ym + pred, dict(weights=ws, lam=lam, loo=ym + loo, press=e)


def sum_scores(X, Wm):
    S = X @ Wm
    good = S.std(0) > 1e-12 * np.maximum(np.abs(S).mean(0), 1e-300)
    return S, good


def zidf_weights(A, Sc_ok, Wm):
    """ZIDF: c_mP x log2(1 + enrichment of P among m's targets) (runs 9-13)."""
    Ab = (A > 0).astype(np.float32)
    tm = np.asarray(Ab.sum(1)).ravel()
    N = max(int((np.asarray(Ab.sum(0)).ravel() > 0).sum()), 1)
    size = np.asarray(Sc_ok.sum(1)).ravel()
    frac = np.asarray((Ab @ Sc_ok.T).todense()) / np.where(size > 0, size, 1)[None, :]
    enr = frac / np.where(tm > 0, tm / N, 1)[:, None]
    return Wm * np.log2(1 + enr)


def plage_block(Zt, Ze, Wm, iters=60):
    """PLAGE on the training people: first principal component of the z-scored targeting miRNAs of each pathway, each miRNA scaled by
    sign(c_mP) sqrt|c_mP| (runs 9-13); all pathways at once by block power iteration on the training correlation matrix; sign set to
    agree with ZSUM on the training people. -> z-scored (train, test)"""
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
    a, b = Zt @ Uload, Ze @ Uload
    ref = Zt @ Wm
    sgn = np.sign(((a - a.mean(0)) * (ref - ref.mean(0))).sum(0))
    sgn[sgn == 0] = 1
    a, b = a * sgn, b * sgn
    z = fit_z(a)
    return apply_z(a, z), apply_z(b, z)


def logsum_load(X, A):
    """Target load of every gene: U_ig = sum_m x_im A_mg (n x genes, dense)."""
    return np.asarray((A.T @ X.T).T, dtype=np.float32)


def logsum_fold(U, tr, te):
    """log(1 + U / median of the training people's positive load) per gene."""
    Ut = U[tr]
    med = np.nanmedian(np.where(Ut > 0, Ut, np.nan), axis=0)
    med = np.where(np.isfinite(med) & (med > 0), med, 1.0).astype(np.float32)
    return np.log1p(np.clip(U[tr], 0, None) / med), np.log1p(np.clip(U[te], 0, None) / med)


def fold_features_cfg(M, tr, te, S=None, Zt=None, Ze=None, Wm=None, Wz=None, LUt=None, LUe=None, Sw=None):
    """Pathway features of training and test people for one aggregation; every location and scale from the training people."""
    if M == "SUM":
        a, b = S[tr], S[te]
        p = fit_scale(a)
        return apply_scale(a, p), apply_scale(b, p)
    if M in ("ZSUM", "ZIDF"):
        Wx = Wm if M == "ZSUM" else Wz
        a, b = Zt @ Wx, Ze @ Wx
        p = fit_scale(a)
        return apply_scale(a, p), apply_scale(b, p)
    if M == "LOGSUM":
        a, b = np.asarray((Sw @ LUt.T).T), np.asarray((Sw @ LUe.T).T)
        z = fit_z(a)
        return apply_z(a, z), apply_z(b, z)
    if M == "PLAGE":
        return plage_block(Zt, Ze, Wm)
    raise ValueError(M)


def nnls_stack(Ztr, ytr, Zte):
    ym, zm = ytr.mean(), Ztr.mean(0)
    try:
        w, _ = nnls(Ztr - zm, ytr - ym, maxiter=50 * Ztr.shape[1])
    except Exception:  # noqa: BLE001
        w = np.zeros(Ztr.shape[1])
    if not np.isfinite(w).all() or w.sum() <= 0:
        j = int(np.argmin(((Ztr - ytr[:, None]) ** 2).sum(0)))
        w = np.zeros(Ztr.shape[1])
        w[j] = 1.0
    return ym + (Zte - zm) @ w, w
