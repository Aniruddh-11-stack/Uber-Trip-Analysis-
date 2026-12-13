"""Save the forecasts the dashboard shows: LightGBM + ACI with integer-aware feedback.

    python -m research.export_app
"""
import numpy as np
import pandas as pd

from . import conformal as C
from .data import load_panel
from .run import RES, SPLITS, GAMMAS, block, forecasts, tune


def main():
    for ds, (te, ce) in SPLITS.items():
        Y, idx, _, A = load_panel(ds)
        te, ce = (idx.get_loc(pd.Timestamp(x)) for x in (te, ce))
        m = Y[:te].mean(0)
        Q = forecasts(ds, "LightGBM", Y, idx, A, te)
        cal, test = block(Y, Q, te, ce), block(Y, Q, ce, len(Y))
        cfg = {(g,): (lambda c, t, g=g: C.aci_zone(c, t, g, lattice=True)) for g in GAMMAS}
        lo, hi = C.to_counts(*cfg[tune(cfg, cal, m, m > 0)](cal, test))
        np.savez_compressed(
            RES / f"app_{ds}.npz", start=str(idx[ce]), train_mean=m.astype(np.float32),
            lo=lo.astype(np.int16), hi=hi.astype(np.int16), mid=test["mid"].astype(np.float32).round(1),
            naive=Y[ce - 168:len(Y) - 168].astype(np.int16))


if __name__ == "__main__":
    main()
