import numpy as np
import pandas as pd

from research import conformal as C
from research.forecast import features


def blocks(T=3000, N=12, seed=0, shift=1.0):
    r = np.random.default_rng(seed)
    lam = np.geomspace(0.05, 40, N)
    def block(T, f):
        y = r.poisson(lam * f, (T, N)).astype(float)
        m = np.tile(lam, (T, 1))
        return dict(y=y, lo=0.8 * m, mid=m, hi=1.2 * m)   # deliberately too narrow
    A = np.zeros((N, N)); i = np.arange(N - 1); A[i, i + 1] = A[i + 1, i] = 1
    return block(500, 1), block(T, shift), A, lam


def test_pooling_matrix_properties():
    _, _, A, lam = blocks()
    W = C.pooling_matrix(A, lam, 5.0)
    assert np.allclose(W, W.T) and np.linalg.eigvalsh(W).min() > 0
    assert np.allclose(W.sum(1), 1) and W.min() >= 0
    assert W[0, 0] < W[-1, -1]                     # quiet zone leans on neighbours more
    assert np.allclose(C.pooling_matrix(A, lam, 0.0), np.eye(len(A)))


def test_every_zone_covered_after_demand_doubles():
    cal, test, A, lam = blocks(T=6000, shift=2.0)
    W = C.pooling_matrix(A, lam, 5.0)
    cover = C.evaluate(test["y"], *C.spact(cal, test, W), test["mid"])[0]
    gap = lambda T: np.abs(cover[:T].mean(0) - 0.9).max()
    assert gap(6000) < gap(1500) / 2               # worst zone's error shrinks like 1/T
    assert cover[3000:].mean(0).min() > 0.88       # once the shift has been absorbed
    static = C.evaluate(test["y"], *C.cqr_zone(cal, test), test["mid"])[0].mean(0)
    assert static.min() < 0.5                      # fixed margins never recover


def test_coverage_error_equals_tracker_drift_over_time():
    """The identity behind the guarantee: mean err - alpha = (theta_T - theta_0)/(eta T)."""
    cal, test, A, lam = blocks(T=2000, shift=1.5)
    W, eta = C.pooling_matrix(A, lam, 5.0), 0.05
    lo, hi = C.spact(cal, test, W, eta)
    q = (hi - test["hi"]) / C.scale_of(test["mid"])
    theta = np.linalg.solve(W, (q[-1] - q[0]))     # tracker after T-1 updates
    miss = (C.scores(test["y"], lo, hi) > 1e-9)[:-1].mean(0)
    assert np.allclose(miss - C.ALPHA, theta / (eta * (len(q) - 1)), atol=1e-6)


def test_no_lookahead():
    """Changing outcomes from hour t on must not alter intervals up to and including t."""
    cal, test, A, lam = blocks(T=300)
    W = C.pooling_matrix(A, lam, 5.0)
    later = {**test, "y": test["y"].copy()}; later["y"][150:] += 50
    for f in (C.aci_zone, C.contina, lambda c, t: C.spact(c, t, W)):
        a, b = f(cal, test), f(cal, later)
        assert np.array_equal(a[0][:151], b[0][:151]) and np.array_equal(a[1][:151], b[1][:151])
        assert not np.array_equal(a[1][151:], b[1][151:])


def test_features_use_only_the_past():
    r = np.random.default_rng(0)
    Y = r.poisson(3, (400, 5)); A = np.ones((5, 5)) - np.eye(5)
    idx = pd.date_range("2014-04-01", periods=400, freq="h")
    Y2 = Y.copy(); Y2[300:] += 99
    a, b = features(Y, idx, A, 250), features(Y2, idx, A, 250)
    assert np.array_equal(a[:301], b[:301], equal_nan=True)
    assert a[200, 0, 0] == Y[199, 0] and np.isclose(a[200, 0, 8], Y[176:200, 0].mean())


def test_integer_snapping_never_changes_coverage():
    r = np.random.default_rng(1)
    y = r.poisson(2, 20000); lo = r.uniform(-3, 4, 20000); hi = lo + r.uniform(0, 5, 20000)
    l, h = C.to_counts(lo, hi)
    assert np.array_equal((y >= lo) & (y <= hi), (y >= l) & (y <= h))


def test_winkler_by_hand():
    cover, width, w = C.evaluate(np.array([[5.0], [12.0]]), np.array([[3.2], [3.2]]), np.array([[10.9], [10.9]]), np.array([[7.0], [7.0]]))
    assert cover.ravel().tolist() == [True, False]
    assert width.ravel().tolist() == [6, 6] and np.allclose(w.ravel(), [6, 6 + 20 * 2])


def quiet(T=8000, N=20, seed=0):
    """Zones where {0} alone covers ~97% of hours."""
    r = np.random.default_rng(seed)
    b = lambda T: dict(y=r.poisson(0.03, (T, N)).astype(float), lo=np.zeros((T, N)),
                       mid=np.zeros((T, N)), hi=np.full((T, N), 0.1))
    return b(500), b(T)


def test_plain_adaptive_methods_issue_empty_intervals_and_fix_prevents_it():
    cal, test = quiet()
    for f in (C.aci_zone, C.contina):
        kw = dict(gamma=0.02)
        l, h = C.to_counts(*f(cal, test, **kw)); assert (h < l).mean() > 0.01
        l, h = C.to_counts(*f(cal, test, lattice=True, **kw)); assert (h >= l).all()
        plain, fixed = (C.evaluate(test["y"], *f(cal, test, lattice=x, **kw), test["mid"]) for x in (False, True))
        assert fixed[0].mean() > plain[0].mean()


def test_integer_aware_aci_respects_miss_rate_bound():
    cal, test, _, _ = blocks(T=4000, shift=1.6)
    g = 0.02
    cover = C.evaluate(test["y"], *C.aci_zone(cal, test, g, lattice=True), test["mid"])[0]
    assert (1 - cover.mean(0)).max() <= C.ALPHA + (C.ALPHA + g) / (g * len(cover)) + 0.01


def test_fix_has_no_lookahead():
    cal, test, _, _ = blocks(T=300)
    later = {**test, "y": test["y"].copy()}; later["y"][150:] += 50
    a, b = (C.aci_zone(cal, x, 0.02, lattice=True) for x in (test, later))
    assert np.array_equal(a[0][:151], b[0][:151]) and np.array_equal(a[1][:151], b[1][:151])


def test_every_kind_of_empty_interval_is_scored_alike():
    y, mid = np.array([[0.0, 0.0, 3.0]]), np.zeros((1, 3))
    a = C.evaluate(y, np.full((1, 3), np.inf), np.full((1, 3), -np.inf), mid)
    b = C.evaluate(y, np.full((1, 3), 0.6), np.full((1, 3), 0.4), mid)
    assert all(np.array_equal(u, v) for u, v in zip(a, b))
    assert not a[0].any() and a[2].ravel().tolist() == [0, 0, 60]
