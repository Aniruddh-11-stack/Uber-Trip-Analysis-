"""Full experiment. Everything is tuned on the calibration month; the test block is
scored once.   python -m research.run
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import conformal as C
from .data import load_panel
from .forecast import graph_net_quantiles, lightgbm_quantiles, seasonal_naive

HERE = Path(__file__).parent
RES, CACHE = HERE / "results", HERE / "cache"
#            train ends     calibration ends = test starts
SPLITS = {"uber2014": ("2014-08-01", "2014-09-01"), "uber2015": ("2015-04-01", "2015-05-01")}
MODELS = {"LightGBM": lightgbm_quantiles, "GraphNet": graph_net_quantiles}
STRATA = [(0, 0.5, "<0.5"), (0.5, 2, "0.5-2"), (2, 10, "2-10"), (10, np.inf, ">=10")]
GAMMAS = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05)
ETAS = (0.005, 0.01, 0.02, 0.05, 0.1)
KAPPAS = (0.3, 1, 3, 10, 30)


def forecasts(ds, model, Y, idx, A, train_end, seed=0):
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"{ds}_{model}_{seed}.npy"
    if not f.exists():
        np.save(f, MODELS[model](Y, idx, A, train_end, seed=seed).astype(np.float32))
    return np.load(f).astype(float)


def block(Y, Q, a, b):
    return dict(y=Y[a:b].astype(float), lo=Q[a:b, :, 0], mid=Q[a:b, :, 1], hi=Q[a:b, :, 2])


def normalised_winkler(y, lo, hi, mid, m):
    """Winkler divided by sqrt(1 + mean demand), so a quiet zone counts as much as Midtown."""
    return C.evaluate(y, lo, hi, mid)[2] / np.sqrt(1 + m)


def grid(A, m, A_placebo):
    P = lambda k, adj=A, aware=True: C.pooling_matrix(adj, m, k, aware)
    Ws = {k: P(k) for k in KAPPAS}
    Wu = {k: P(k, A, False) for k in KAPPAS}
    Wr = {k: P(k, A_placebo) for k in KAPPAS}
    sp = lambda Wd: {(e, k): (lambda c, t, e=e, k=k: C.spact(c, t, Wd[k], e)) for e in ETAS for k in KAPPAS}
    return {
        "Uncalibrated quantiles": {(): C.raw},
        "CQR, one margin": {(): C.cqr_global},
        "CQR, per zone": {(): C.cqr_zone},
        "ACI, per zone": {(g,): (lambda c, t, g=g: C.aci_zone(c, t, g)) for g in GAMMAS},
        "CONTINA": {(g,): (lambda c, t, g=g: C.contina(c, t, g)) for g in GAMMAS},
        "Tracker, no pooling": {(e,): (lambda c, t, e=e: C.spact(c, t, None, e)) for e in ETAS},
        "SPACT, uniform pooling": sp(Wu),
        "SPACT, random map": sp(Wr),
        "SPACT": sp(Ws),
    }


def tune(configs, cal, m, keep):
    """Initialise on the first half of calibration, run online on the second half."""
    if len(configs) == 1:
        return next(iter(configs))
    h = len(cal["y"]) // 2
    a, b = ({k: v[s] for k, v in cal.items()} for s in (slice(0, h), slice(h, None)))
    return min(configs, key=lambda p: normalised_winkler(b["y"], *configs[p](a, b), b["mid"], m)[:, keep].mean())


def block_bootstrap(d, days=3, reps=2000, seed=0):
    """CI for the mean of an hourly series, resampling blocks of consecutive days."""
    d = d[: len(d) // 24 * 24].reshape(-1, 24).mean(1)
    n, r = len(d), np.random.default_rng(seed)
    start = r.integers(0, n - days + 1, (reps, int(np.ceil(n / days))))
    idx = (start[..., None] + np.arange(days)).reshape(reps, -1)[:, :n]
    return np.quantile(d[idx].mean(1), [0.025, 0.975])


def summarise(cover, width, wink, y, m, keep):
    out = {"coverage": cover[:, keep].mean(), "min_zone_coverage": cover[:, keep].mean(0).min(),
           "zones_below_85pct": int((cover[:, keep].mean(0) < 0.85).sum()),
           "width": width[:, keep].mean(), "norm_winkler": wink[:, keep].mean()}
    for a, b, name in STRATA:
        z = keep & (m >= a) & (m < b)
        out[f"cov {name}"] = cover[:, z].mean()
        out[f"width {name}"] = width[:, z].mean()
        out[f"nw {name}"] = wink[:, z].mean()
        hit = y[:, z] > 0
        out[f"cov|y>0 {name}"] = cover[:, z][hit].mean()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    args = ap.parse_args()
    RES.mkdir(exist_ok=True)
    rows, points, pairs, cold = [], [], [], []
    for ds, (te, ce) in SPLITS.items():
        Y, idx, zones, A = load_panel(ds)
        te, ce = (idx.get_loc(pd.Timestamp(x)) for x in (te, ce))
        m = Y[:te].mean(0)
        keep = m > 0                     # zones with no trip at all in training are trivial
        perm = np.random.default_rng(0).permutation(len(A))
        configs = grid(A, m, A[np.ix_(perm, perm)])
        yt = Y[ce:].astype(float)
        naive = np.abs(yt - seasonal_naive(Y)[ce:])[:, keep].mean()
        for model in args.models:
            Q = forecasts(ds, model, Y, idx, A, te)
            cal, test = block(Y, Q, te, ce), block(Y, Q, ce, len(Y))
            e = np.abs(yt - test["mid"])[:, keep]
            points.append(dict(dataset=ds, model=model, MAE=e.mean(), seasonal_naive_MAE=naive,
                               city_bias=float((test["mid"] - yt).sum() / yt.sum())))
            nw = {}
            for name, cfg in configs.items():
                best = tune(cfg, cal, m, keep)
                cover, width, w = C.evaluate(yt, *cfg[best](cal, test), test["mid"])
                nw[name] = w / np.sqrt(1 + m)
                rows.append(dict(dataset=ds, model=model, method=name, params=str(best),
                                 **summarise(cover, width, nw[name], yt, m, keep)))
                # Cold start: only the last `d` calibration days are available.
                if name in ("CQR, per zone", "CONTINA", "Tracker, no pooling", "SPACT"):
                    for d in (2, 7, 14, 30):
                        short = {k: v[-24 * d:] for k, v in cal.items()}
                        c2, _, w2 = C.evaluate(yt, *cfg[best](short, test), test["mid"])
                        w2 = w2 / np.sqrt(1 + m)
                        cold.append(dict(dataset=ds, model=model, method=name, days=d,
                                         norm_winkler=w2[:, keep].mean(), quiet=w2[:, keep & (m < 2)].mean(),
                                         min_zone_coverage=c2[:, keep].mean(0).min()))
            for ref in ("CQR, per zone", "ACI, per zone", "CONTINA", "Tracker, no pooling",
                        "SPACT, uniform pooling", "SPACT, random map"):
                for g, z in {"all": keep, "quiet (<2/h)": keep & (m < 2), "busy (>=2/h)": m >= 2}.items():
                    base = nw[ref][:, z].mean(1)
                    d = nw["SPACT"][:, z].mean(1) - base
                    lo, hi = block_bootstrap(d) / base.mean() * 100
                    pairs.append(dict(dataset=ds, model=model, versus=ref, zones=g,
                                      change_pct=d.mean() / base.mean() * 100, ci_low=lo, ci_high=hi))
            print(f"done {ds} {model}", flush=True)
    for n, r in dict(methods=rows, point_forecasts=points, paired=pairs, cold_start=cold).items():
        pd.DataFrame(r).round(5).to_csv(RES / f"{n}.csv", index=False)


if __name__ == "__main__":
    main()
