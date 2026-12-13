"""Stage 2: does integer-aware feedback help in quiet zones? See PROTOCOL.md.

    python -m research.confirm
"""
import numpy as np
import pandas as pd

from . import conformal as C
from .data import load_panel
from .run import GAMMAS, ETAS, MODELS, RES, block, block_bootstrap, forecasts, summarise, tune

#  name            panel       train start   train end     cal end       test end      status
FOLDS = [
    ("Jul 2014", "uber2014", "2014-04-01", "2014-06-01", "2014-07-01", "2014-08-01", "confirmatory"),
    ("Mar 2015", "uber2015", "2015-01-01", "2015-02-15", "2015-03-01", "2015-04-01", "confirmatory"),
    ("Sep 2014", "uber2014", "2014-04-01", "2014-08-01", "2014-09-01", "2014-10-01", "exploratory"),
    ("May-Jun 2015", "uber2015", "2015-01-01", "2015-04-01", "2015-05-01", "2015-07-01", "exploratory"),
]
VARIANTS = {"original": False, "fill only": "fill", "integer-aware": True}


def families(lattice):
    return {
        "ACI": {(g,): (lambda c, t, g=g: C.aci_zone(c, t, g, lattice=lattice)) for g in GAMMAS},
        "CONTINA": {(g,): (lambda c, t, g=g: C.contina(c, t, g, lattice=lattice)) for g in GAMMAS},
        "CONTINA (published rate)": {(): lambda c, t: C.contina(c, t, 0.005, lattice=lattice)},
        "Tracker": {(e,): (lambda c, t, e=e: C.spact(c, t, None, e, lattice=lattice)) for e in ETAS},
    }


def main():
    rows, pairs, sens = [], [], []
    for fold, ds, _, te, ce, end, status in FOLDS:
        Y, idx, zones, A = load_panel(ds)
        te, ce = (idx.get_loc(pd.Timestamp(x)) for x in (te, ce))
        n = (pd.Timestamp(end) - idx[0]) // pd.Timedelta("1h")
        Y, idx = Y[:n], idx[:n]
        m = Y[:te].mean(0)
        keep = m > 0
        groups = {"quiet": keep & (m < 2), "busy": m >= 2, "all": keep}
        yt = Y[ce:].astype(float)
        for model in MODELS:
            tag = ds if status == "exploratory" else fold.replace(" ", "")
            Q = forecasts(tag, model, Y, idx, A, te)
            cal, test = block(Y, Q, te, ce), block(Y, Q, ce, n)
            info = dict(fold=fold, status=status, model=model)

            def score(method, variant, params, lo, hi):
                cover, width, w = C.evaluate(yt, lo, hi, test["mid"])
                w = w / np.sqrt(1 + m)
                l, h = C.to_counts(lo, hi)
                empty, q = h < l, groups["quiet"]
                rows.append(dict(**info, method=method, variant=variant, params=str(params),
                                 **summarise(cover, width, w, yt, m, keep),
                                 **{f"winkler_{g}": w[:, z].mean() for g, z in groups.items()},
                                 **{f"coverage_{g}": cover[:, z].mean() for g, z in groups.items()},
                                 empty_quiet=empty[:, q].mean(),
                                 empty_share_of_quiet_misses=(empty & ~cover)[:, q].sum() / max((~cover)[:, q].sum(), 1)))
                return w

            score("Uncalibrated quantiles", "-", (), *C.raw(cal, test))
            score("CQR, per zone", "-", (), *C.cqr_zone(cal, test))
            nw = {}
            for variant, lat in VARIANTS.items():
                for name, cfg in families(lat).items():
                    best = tune(cfg, cal, m, keep)
                    nw[name, variant] = score(name, variant, best, *cfg[best](cal, test))
            for name in families(False):
                for variant in ("integer-aware", "fill only"):
                    for g, z in groups.items():
                        base = nw[name, "original"][:, z].mean(1)
                        d = nw[name, variant][:, z].mean(1) - base
                        lo, hi = block_bootstrap(d) / base.mean() * 100
                        pairs.append(dict(**info, method=name, variant=variant, zones=g,
                                          change_pct=d.mean() / base.mean() * 100, ci_low=lo, ci_high=hi))
            for g in GAMMAS:
                for name, f in (("ACI", C.aci_zone), ("CONTINA", C.contina)):
                    for variant in ("original", "integer-aware"):
                        lo, hi = f(cal, test, g, lattice=VARIANTS[variant])
                        c, _, w = C.evaluate(yt, lo, hi, test["mid"])
                        l, h = C.to_counts(lo, hi)
                        q = groups["quiet"]
                        sens.append(dict(**info, method=name, variant=variant, gamma=g,
                                         winkler_quiet=(w / np.sqrt(1 + m))[:, q].mean(),
                                         coverage_quiet=c[:, q].mean(), empty_quiet=(h < l)[:, q].mean()))
            print("done", fold, model, flush=True)
    for name, r in dict(confirm_methods=rows, confirm_paired=pairs, confirm_rates=sens).items():
        pd.DataFrame(r).round(5).to_csv(RES / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
