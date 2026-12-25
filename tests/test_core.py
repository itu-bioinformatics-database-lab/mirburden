import numpy as np
import scipy.sparse as sp

from mirburden import core, engine
from mirburden.names import build_canon, key_of, mkey, stems_of


def test_closed_form_loo_equals_refitting():
    rng = np.random.default_rng(0)
    for p in (8, 120):
        a = rng.normal(size=(40, p))
        a = (a - a.mean(0)) / a.std(0)          # features are standardized on the training people, as in miRBurden
        y = rng.normal(size=40)
        _, inf = core.ridge_blocks([a], [a[:0]], y)
        lam = inf["lam"]
        A = a / np.sqrt(p)
        loo = np.empty(40)
        for i in range(40):
            m = np.arange(40) != i
            ym, am = y[m].mean(), A[m].mean(0)      # free (unpenalized) intercept: centre both sides
            Ac = A[m] - am
            beta = np.linalg.solve(Ac.T @ Ac + lam * np.eye(p), Ac.T @ (y[m] - ym)) if p <= 39 else \
                Ac.T @ np.linalg.solve(Ac @ Ac.T + lam * np.eye(39), y[m] - ym)
            loo[i] = ym + (A[i] - am) @ beta
        assert np.max(np.abs(loo - inf["loo"])) < 1e-6


def test_coefficients_reproduce_predictions():
    rng = np.random.default_rng(1)
    for p in (5, 150):
        a, b = rng.normal(size=(60, p)), rng.normal(size=(9, p))
        y = rng.normal(size=60)
        pr, inf = core.ridge_blocks([a], [b], y, return_coef=True)
        assert np.allclose(pr, inf["intercept"] + b @ inf["coef"], atol=1e-9)


def test_no_leakage_from_held_out_people():
    """Training features and the training LOO predictions do not change when held-out people's data change."""
    rng = np.random.default_rng(2)
    n, m, g = 80, 30, 200
    X = rng.lognormal(3, 1, (n, m))
    A = sp.csr_matrix((rng.random((m, g)) < 0.1).astype(np.float32))
    Sc = sp.csr_matrix((rng.random((25, g)) < 0.15).astype(np.float32))
    w = np.ones(g, np.float32)
    y = (rng.random(n) < 0.5).astype(float)
    tr = np.arange(n) >= 10
    te = ~tr
    for M in ("LOGSUM", "ZSUM", "ZIDF", "PLAGE"):
        P = engine.config_parts(A, Sc, w, M)
        if M == "LOGSUM":
            P["Sw"] = sp.csr_matrix(Sc[P["cols"]].multiply(w[None, :]))
        X2 = X.copy()
        X2[te] *= rng.lognormal(0, 2, (te.sum(), m))
        a1, _, _ = engine.fit_features(M, P, X, np.log2(X + 1), tr, te)
        a2, _, _ = engine.fit_features(M, P, X2, np.log2(X2 + 1), tr, te)
        assert np.allclose(a1, a2), M
        l1 = core.ridge_blocks([a1], [a1[:0]], y[tr])[1]["loo"]
        l2 = core.ridge_blocks([a2], [a2[:0]], y[tr])[1]["loo"]
        assert np.allclose(l1, l2), M


def test_apply_equals_fit_on_the_same_people():
    rng = np.random.default_rng(3)
    n, m, g = 70, 30, 200
    X = rng.lognormal(3, 1, (n, m))
    L = np.log2(X + 1)
    A = sp.csr_matrix((rng.random((m, g)) < 0.1).astype(np.float32))
    Sc = sp.csr_matrix((rng.random((25, g)) < 0.15).astype(np.float32))
    w = rng.random(g).astype(np.float32)
    allp = np.ones(n, bool)
    for M in core.METHODS:
        P = engine.config_parts(A, Sc, w, M)
        if M == "LOGSUM":
            P["Sw"] = sp.csr_matrix(Sc[P["cols"]].multiply(w[None, :]))
        _, good = core.sum_scores(X, P["Wm"])
        a, _, par = engine.fit_features(M, P, X, L, allp, ~allp, good)
        b = engine.apply_features(M, P, par, X, L)
        assert np.allclose(a, b, atol=1e-5), M


def test_names():
    assert mkey("hsa-miR-21-5p") == "mir-21-5p" and mkey("hsa-let-7a-3p") == "let-7a-3p"
    assert stems_of("hsa-miR-132-3p") == ["mir-132"] and stems_of("hsa-mir-124-1") == ["mir-124"]
    assert stems_of("hsa-miR-20a_hsa-miR-20b") == ["mir-20a", "mir-20b"]
    canon = build_canon([["hsa-miR-20a_hsa-miR-20b", "hsa-miR-21"]])
    assert key_of("hsa-miR-20b-5p", canon) == "mir-20a+mir-20b" and key_of("hsa-miR-21-3p", canon) == "mir-21"


def test_folds_keep_people_together():
    rng = np.random.default_rng(4)
    y = (rng.random(200) < 0.4).astype(float)
    groups = np.repeat(np.arange(100), 2).astype(str)
    f = engine.make_folds(y, "binary", groups, 1)
    assert all(len(set(f[groups == g])) == 1 for g in np.unique(groups))
    assert set(f) == set(range(10))
