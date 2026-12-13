"""Online interval calibration for many zones at once.

Arrays are [hours, zones]. Every method sees the outcome of hour t only after
issuing the interval for hour t.

Contribution: integer-aware feedback (`lattice=True`), usable with any adaptive
conformal method. Demand is a whole number, so an interval cannot usefully shrink below
one value. In quiet zones {0} alone may cover more than the 90% target; an ordinary
adaptive method reads that as "too wide", keeps shrinking, and ends up issuing EMPTY
intervals to force misses. Here (1) an empty interval is replaced by the single most
plausible count, and (2) the tracker does not shrink further while it is at that floor.

Guarantee for ACI with this change, for every zone and any demand process:
    miss rate over T hours <= alpha + (alpha_1 + gamma) / (gamma T).
Proof: ACI sets a_{t+1} = a_t + gamma (alpha - err_t). Step (2) only cancels increases
(err_t = 0), so a_{T+1} <= a_1 + gamma * sum(alpha - err_t), hence
mean err - alpha <= (a_1 - a_{T+1}) / (gamma T). When a_t < 0 the interval is the whole
line, err_t = 0 and a cannot fall further, so a_{T+1} >= -gamma. Step (1) only adds
covered values. The price is one-sided validity: quiet zones may cover more than 90%,
which is unavoidable for counts. (As in CONTINA, the code uses twice the largest recent
score in place of an infinite interval, so the bound is exact only for that idealised form.)

`spact` is the stage-1 idea, pooling trackers over the zone map. It did not work and is
kept, with its ablations, so the negative result can be reproduced. See PROTOCOL.md.
"""
import numpy as np

ALPHA = 0.1


def scores(y, lo, hi, scale=1.0):
    """CQR score: > 0 outside the base interval, < 0 inside."""
    return np.maximum(lo - y, y - hi) / scale


def to_counts(lo, hi):
    """Snap to whole, non-negative trips. Counts are integers >= 0, so this never
    changes whether an outcome is covered; it only removes impossible width."""
    lo, hi = np.maximum(np.ceil(lo - 1e-9), 0), np.floor(hi + 1e-9)
    return lo, hi  # hi < lo means the empty set


def scale_of(mid):
    return np.sqrt(1.0 + np.maximum(mid, 0))


def conformal_quantile(s, alpha=ALPHA, axis=0):
    n = s.shape[axis]
    k = min(int(np.ceil((n + 1) * (1 - alpha))), n) - 1
    return np.take(np.sort(s, axis=axis), k, axis=axis)


# ---------- baselines ----------

def raw(cal, test):
    return test["lo"], test["hi"]


def cqr_global(cal, test):
    """One margin for the whole city."""
    q = conformal_quantile(scores(cal["y"], cal["lo"], cal["hi"]).reshape(-1))
    return test["lo"] - q, test["hi"] + q


def cqr_zone(cal, test):
    """One fixed margin per zone (Mondrian conformal, Romano et al. 2019 scores)."""
    q = conformal_quantile(scores(cal["y"], cal["lo"], cal["hi"]))
    return test["lo"] - q, test["hi"] + q


def lattice_floor(lo, hi, mid):
    """Smallest sensible interval for a count is one integer. Replace any interval that
    contains no integer by the whole number nearest the median forecast, and flag
    intervals that are already down to a single value ("floored")."""
    l, h = to_counts(lo, hi)
    point = np.maximum(np.rint(mid), 0)
    empty = h < l
    return np.where(empty, point, lo), np.where(empty, point, hi), h <= l


def _feedback(y, lo, hi, floored, lattice):
    """err_t, with the shrink step cancelled (err = alpha) where an interval that covers
    cannot get any smaller. Without this the tracker winds up: it keeps shrinking a
    {0} interval that over-covers by necessity until it issues empty intervals.

    lattice: False = original method; "fill" = ablation, only replace empty intervals;
    True = also cancel the shrink step."""
    err = ((y < lo) | (y > hi)).astype(float)
    return np.where(floored & (err == 0), ALPHA, err) if lattice is True else err


def _adaptive_level(cal, test, step, lattice=False):
    """Shared engine for ACI and CONTINA: rolling score window, adaptive level."""
    E = scores(cal["y"], cal["lo"], cal["hi"]).copy()
    n, N = E.shape
    a = np.full(N, ALPHA)
    lo, hi = np.empty_like(test["lo"]), np.empty_like(test["hi"])
    S = scores(test["y"], test["lo"], test["hi"])
    cols = np.arange(N)
    for t in range(len(S)):
        srt = np.sort(E, 0)
        k = np.clip(np.ceil((n + 1) * (1 - a)).astype(int), 1, n) - 1
        q = srt[k, cols]
        q = np.where(a < 0, 2 * np.abs(srt[-1]), q)     # CONTINA's stand-in for +infinity
        q = np.where(a > 1, -np.inf, q)                 # empty set
        lo[t], hi[t] = test["lo"][t] - q, test["hi"][t] + q
        floored = False
        if lattice:
            lo[t], hi[t], floored = lattice_floor(lo[t], hi[t], test["mid"][t])
        a = step(a, _feedback(test["y"][t], lo[t], hi[t], floored, lattice))
        E[t % n] = S[t]
    return lo, hi


def aci_zone(cal, test, gamma=0.005, lattice=False):
    """Adaptive conformal inference (Gibbs & Candes, NeurIPS 2021), one per zone."""
    return _adaptive_level(cal, test, lambda a, e: a + gamma * (ALPHA - e), lattice)


def contina(cal, test, gamma=0.005, beta=0.99, eps=np.exp(-8), lattice=False):
    """CONTINA (Yang et al., Transportation Research Part C), eqs. 8-12.
    Our data has pickups only, so err averages one flow instead of two."""
    v = np.zeros(test["lo"].shape[1])

    def step(a, e):
        v[:] = beta * v + (1 - beta) * (e - ALPHA) ** 2
        return a - gamma / (np.sqrt(v) + eps) * (e - ALPHA)

    return _adaptive_level(cal, test, step, lattice)


# ---------- stage 1: pooled trackers (negative result) ----------

def pooling_matrix(A, mean_demand, kappa, sparsity_aware=True):
    tau = 1 / (1 + mean_demand) if sparsity_aware else np.ones(len(A))
    C = kappa * A * np.sqrt(np.outer(tau, tau))
    return np.linalg.inv(np.eye(len(A)) + np.diag(C.sum(1)) - C)


def spact(cal, test, W=None, eta=0.05, lattice=False):
    """W=None is the no-pooling ablation: independent quantile trackers per zone."""
    N = test["lo"].shape[1]
    W = np.eye(N) if W is None else W
    sc, st = scale_of(cal["mid"]), scale_of(test["mid"])
    q0 = W @ conformal_quantile(scores(cal["y"], cal["lo"], cal["hi"], sc))
    theta = np.zeros(N)
    lo, hi = np.empty_like(test["lo"]), np.empty_like(test["hi"])
    for t in range(len(lo)):
        q = q0 + W @ theta
        lo[t], hi[t] = test["lo"][t] - q * st[t], test["hi"][t] + q * st[t]
        floored = False
        if lattice:
            lo[t], hi[t], floored = lattice_floor(lo[t], hi[t], test["mid"][t])
        theta += eta * (_feedback(test["y"][t], lo[t], hi[t], floored, lattice) - ALPHA)
    return lo, hi


# ---------- evaluation ----------

def evaluate(y, lo, hi, mid):
    """Per-cell coverage, width and interval (Winkler) score on integer intervals.
    Winkler is a proper score: lower is better, and neither wide nor overconfident
    intervals can game it.

    It is undefined for an empty interval. We use the convention most favourable to
    methods that issue them: score it as the single best guess, round(mid). Coverage still
    counts it as a miss. Any gain from avoiding empty intervals is therefore NOT an
    artefact of how they are penalised."""
    lo, hi = to_counts(lo, hi)
    empty = hi < lo
    point = np.maximum(np.rint(mid), 0)
    lo, hi = np.where(empty, point, lo), np.where(empty, point, hi)
    cover = (y >= lo) & (y <= hi) & ~empty
    width = hi - lo
    wink = width + 2 / ALPHA * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
    return cover, width, wink
