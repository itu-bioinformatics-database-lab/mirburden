"""The tool computes exactly what the paper's analysis code computed (reference_paper_core.py is a verbatim copy)."""
import numpy as np
import scipy.sparse as sp

import reference_paper_core as ref
from mirburden import core, engine


def _world(seed=0, n=90, m=40, g=300, P=30):
    rng = np.random.default_rng(seed)
    X = rng.lognormal(3, 1.2, (n, m))
    L = np.log2(X + 1)
    A = sp.csr_matrix((rng.random((m, g)) < 0.08).astype(np.float32))
    Sc = sp.csr_matrix((rng.random((P, g)) < 0.12).astype(np.float32))
    w = rng.random(g).astype(np.float32)
    y = (rng.random(n) < 0.45).astype(float)
    tr = np.ones(n, bool)
    tr[rng.choice(n, n // 10, replace=False)] = False
    return X, L, A, Sc, w, y, tr, ~tr


def test_pathway_weights_identical():
    X, L, A, Sc, w, y, tr, te = _world()
    W1, ok1 = core.pathway_weights(A, w, Sc)
    W2, ok2 = ref.pathway_weights(A, w, Sc)
    assert np.array_equal(ok1, ok2) and np.allclose(W1, W2, atol=0, rtol=0)


def test_ridge_identical_primal_and_dual():
    rng = np.random.default_rng(1)
    for p in (10, 200):
        a, b = rng.normal(size=(80, p)), rng.normal(size=(8, p))
        y = rng.normal(size=80)
        p1, i1 = core.ridge_blocks([a], [b], y)
        p2, i2 = ref.ridge_blocks([a], [b], y)
        assert np.allclose(p1, p2, atol=1e-12) and np.allclose(i1["loo"], i2["loo"], atol=1e-12) and i1["lam"] == i2["lam"]
        c, d = rng.normal(size=(80, 3)), rng.normal(size=(8, 3))
        q1 = core.ridge_blocks([a, c], [b, d], y, engine.W_CL)[0]
        q2 = ref.ridge_blocks([a, c], [b, d], y, engine.W_CL)[0]
        assert np.allclose(q1, q2, atol=1e-12)


def test_every_scoring_rule_identical():
    X, L, A, Sc, w, y, tr, te = _world(2)
    for M in core.METHODS:
        P = engine.config_parts(A, Sc, w, M)
        if M == "LOGSUM":
            P["Sw"] = sp.csr_matrix(Sc[P["cols"]].multiply(np.asarray(w, np.float32)[None, :]))
        _, good = core.sum_scores(X, P["Wm"])
        a1, b1, _ = engine.fit_features(M, P, X, L, tr, te, good)
        # the paper's computation
        if M == "SUM":
            S, gd = ref.sum_scores(X, P["Wm"])
            a2, b2 = ref.fold_features_cfg("SUM", tr, te, S=S[:, gd])
        elif M == "LOGSUM":
            U = ref.logsum_load(X, A)
            LUt, LUe = ref.logsum_fold(U, tr, te)
            a2, b2 = ref.fold_features_cfg("LOGSUM", tr, te, LUt=LUt, LUe=LUe, Sw=P["Sw"])
        else:
            z = ref.fit_z(L[tr])
            Zt, Ze = ref.apply_z(L[tr], z), ref.apply_z(L[te], z)
            Wz = ref.zidf_weights(A, Sc[P["cols"]], P["Wm"]) if M == "ZIDF" else None
            a2, b2 = ref.fold_features_cfg(M, tr, te, Zt=Zt, Ze=Ze, Wm=P["Wm"], Wz=Wz)
        assert np.allclose(a1, a2, atol=1e-6) and np.allclose(b1, b2, atol=1e-6), M
        assert np.allclose(core.ridge_blocks([a1], [b1], y[tr])[0], ref.ridge_blocks([a2], [b2], y[tr])[0], atol=1e-6), M


def test_stacking_identical():
    rng = np.random.default_rng(3)
    Z, z2, y = rng.normal(size=(70, 25)), rng.normal(size=(7, 25)), rng.normal(size=70)
    p1, w1, _, _ = core.nnls_stack(Z, y, z2)
    p2, w2 = ref.nnls_stack(Z, y, z2)
    assert np.allclose(p1, p2) and np.allclose(w1, w2)
