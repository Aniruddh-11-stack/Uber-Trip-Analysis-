"""Turn the raw FiveThirtyEight trip files into hourly (hour x taxi zone) panels.

No zone is dropped for being quiet: those are the zones this study is about.

    python -m research.data --raw path/to/raw
"""
import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
PANELS = HERE / "panels"
MONTHS_2014 = ["apr", "may", "jun", "jul", "aug", "sep"]


def load_zones(raw):
    """One entry per LocationID: polygon (EPSG:2263, feet), name, borough, centroid."""
    import shapefile
    from pyproj import Transformer
    from shapely.geometry import shape
    from shapely.ops import unary_union

    z = zipfile.ZipFile(Path(raw) / "taxi_zones.zip")
    part = {e: io.BytesIO(z.read(f"taxi_zones/taxi_zones.{e}")) for e in ("shp", "dbf", "shx")}
    polys, meta = {}, {}
    for sr in shapefile.Reader(**part).iterShapeRecords():
        r = sr.record.as_dict()
        zid = int(r["LocationID"])
        polys.setdefault(zid, []).append(shape(sr.shape.__geo_interface__).buffer(0))
        meta[zid] = (r["zone"], r["borough"])
    ids = sorted(polys)
    geoms = [unary_union(polys[i]) for i in ids]
    to_ll = Transformer.from_crs(2263, 4326, always_xy=True)
    lonlat = [to_ll.transform(g.centroid.x, g.centroid.y) for g in geoms]
    table = pd.DataFrame({
        "zone_id": ids,
        "zone": [meta[i][0] for i in ids],
        "borough": [meta[i][1] for i in ids],
        "lon": [p[0] for p in lonlat],
        "lat": [p[1] for p in lonlat],
    })
    return table, geoms


def outlines(table, geoms, tolerance_ft=60):
    """Simplified lon/lat polygons for the dashboard map."""
    from pyproj import Transformer
    from shapely.geometry.polygon import orient
    from shapely.ops import transform

    to_ll = Transformer.from_crs(2263, 4326, always_xy=True).transform
    feats = []
    for zid, g in zip(table.zone_id, geoms):
        g = transform(to_ll, g.simplify(tolerance_ft))
        parts = [p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon"]
        # d3 (used by Plotly) needs clockwise outer rings, or it fills the whole globe.
        polys = [[[[round(x, 5), round(y, 5)] for x, y in ring.coords]
                  for ring in (q.exterior, *q.interiors)] for q in (orient(p, -1.0) for p in parts)]
        feats.append({"type": "Feature", "id": int(zid), "properties": {},
                      "geometry": {"type": "MultiPolygon", "coordinates": polys}})
    return {"type": "FeatureCollection", "features": feats}


def adjacency(geoms, k_min=3, touch_ft=100.0):
    """Symmetric 0/1 adjacency: zones that touch, plus nearest zones for islands."""
    n = len(geoms)
    d = np.array([[a.distance(b) for b in geoms] for a in geoms])
    A = (d <= touch_ft).astype(float)
    np.fill_diagonal(A, 0)
    np.fill_diagonal(d, np.inf)
    for i in range(n):
        if A[i].sum() < k_min:
            A[i, np.argsort(d[i], kind="stable")[:k_min]] = 1
    return np.maximum(A, A.T)


def _panel(hours, zone_ids, ids, start, end):
    idx = pd.date_range(start, end, freq="h", inclusive="left")
    t = ((hours - idx[0]) / pd.Timedelta("1h")).astype(int).to_numpy()
    col = pd.Index(ids).get_indexer(zone_ids)
    ok = (t >= 0) & (t < len(idx)) & (col >= 0)
    Y = np.zeros((len(idx), len(ids)), dtype=np.int32)
    np.add.at(Y, (t[ok], col[ok]), 1)
    return Y, idx, {"trips_in_file": int(len(ok)), "trips_used": int(ok.sum())}


def build_2014(raw, table, geoms):
    from pyproj import Transformer
    from shapely import STRtree, points

    df = pd.concat([
        pd.read_csv(Path(raw) / f"uber-raw-data-{m}14.csv", usecols=["Date/Time", "Lat", "Lon", "Base"])
        for m in MONTHS_2014
    ], ignore_index=True)
    hours = pd.to_datetime(df["Date/Time"], format="%m/%d/%Y %H:%M:%S").dt.floor("h")
    # Coordinates are rounded to 4 decimals, so only unique points need a lookup.
    uniq, inv = np.unique(df[["Lon", "Lat"]].to_numpy(), axis=0, return_inverse=True)
    x, y = Transformer.from_crs(4326, 2263, always_xy=True).transform(uniq[:, 0], uniq[:, 1])
    pt, poly = STRtree(geoms).query(points(x, y), predicate="within")
    zone = np.full(len(uniq), -1)
    zone[pt] = table.zone_id.to_numpy()[poly]
    return *_panel(hours, zone[inv.ravel()], table.zone_id, "2014-04-01", "2014-10-01"), df["Base"].value_counts()


def build_2015(raw, table):
    z = zipfile.ZipFile(Path(raw) / "uber-raw-data-janjune-15.csv.zip")
    with z.open("uber-raw-data-janjune-15.csv") as f:
        df = pd.read_csv(f, usecols=["Dispatching_base_num", "Pickup_date", "locationID"])
    hours = pd.to_datetime(df["Pickup_date"], format="%Y-%m-%d %H:%M:%S").dt.floor("h")
    return *_panel(hours, df["locationID"], table.zone_id, "2015-01-01", "2015-07-01"), df["Dispatching_base_num"].value_counts()


def load_panel(name):
    z = np.load(PANELS / f"{name}.npz")
    idx = pd.date_range(str(z["start"]), periods=len(z["Y"]), freq="h")
    table = pd.read_csv(PANELS / "zones.csv")
    A = np.load(PANELS / "adjacency.npz")["A"].astype(float)
    return z["Y"].astype(np.int32), idx, table, A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    raw = ap.parse_args().raw
    PANELS.mkdir(exist_ok=True)
    table, geoms = load_zones(raw)
    table.to_csv(PANELS / "zones.csv", index=False)
    np.savez_compressed(PANELS / "adjacency.npz", A=adjacency(geoms).astype(np.uint8))
    (PANELS / "zones.geojson").write_text(json.dumps(outlines(table, geoms), separators=(",", ":")))
    info, bases = {"zones": len(table)}, []
    for name, (Y, idx, st, base) in {
        "uber2014": build_2014(raw, table, geoms),
        "uber2015": build_2015(raw, table),
    }.items():
        np.savez_compressed(PANELS / f"{name}.npz", Y=Y, start=str(idx[0]))
        m = Y.mean(0)
        info[name] = {**st, "hours": len(Y), "zones_never_used": int((m == 0).sum()),
                      "zones_mean_below_2_per_hour": int((m < 2).sum()),
                      "share_zero_cells": round(float((Y == 0).mean()), 4)}
        bases.append(pd.DataFrame({"dataset": name, "base": base.index, "trips": base.to_numpy()}))
    pd.concat(bases).to_csv(PANELS / "bases.csv", index=False)
    (PANELS / "info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
