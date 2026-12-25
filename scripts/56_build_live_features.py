"""Stage 56 (Phase 16): live-compatible feature table and 5-horizon targets.

Predictors use only ERA5-type hourly data (what Open-Meteo returns live). Targets are the main
benchmark's IMD >= 2.5 mm labels, shifted so horizon h is the IMD day t+h. Output:
  data/processed/live_features.parquet   station, date, features, y1..y5
  reports/results/live_climatology.json  station -> 365 day-of-year wet probabilities (dev years)
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from indiarain.config import DATA_PROCESSED, DATA_RAW, ROOT, STATIONS
from indiarain.evaluation import cv
from indiarain.live import features as lf

TRAIN_END = pd.Timestamp("2014-12-01")
NAMES = sorted(s.name for s in STATIONS if s.name != "Port Blair")


def read_hourly() -> pd.DataFrame:
    frames = []
    for f in sorted((DATA_RAW / "d4_era5_hourly").glob("*.parquet")):
        d = pd.read_parquet(f).reset_index()
        d["station"] = f.stem.rsplit("_", 1)[0].replace("_", " ")
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def main() -> int:
    base = pd.read_parquet(DATA_PROCESSED / "features_v2.parquet", columns=["station", "date", "y"])
    base = base.sort_values(["station", "date"]).reset_index(drop=True)
    dev = base[(base["date"] <= TRAIN_END) & base["y"].notna()]

    # day-of-year climatology fitted on development rows only
    days = pd.date_range("2001-01-01", "2001-12-31")
    clim = {}
    for st in NAMES:
        tgt = pd.DataFrame({"station": st, "date": days})
        clim[st] = [round(float(v), 5) for v in cv.climatology(dev[dev["station"] == st], tgt)]
    (ROOT / "reports" / "results" / "live_climatology.json").write_text(json.dumps(clim))

    tab = lf.daily_table(read_hourly())
    tab = tab[tab["station"].isin(NAMES)]
    df = base.merge(tab, on=["station", "date"], how="left")
    df = pd.concat([df, lf.calendar(df)], axis=1)
    g = df.groupby("station")
    for h in lf.HORIZONS:
        ok = (g["date"].shift(-(h - 1)) - df["date"]) == pd.Timedelta(days=h - 1)
        df[f"y{h}"] = g["y"].shift(-(h - 1)).where(ok)
        doy = np.minimum((df["date"] + pd.Timedelta(days=h - 1)).dt.dayofyear.to_numpy(), 365) - 1
        arr = np.array([clim[s] for s in NAMES])
        sidx = df["station"].map({n: i for i, n in enumerate(NAMES)}).to_numpy()
        df[f"c_normal_h{h}"] = arr[sidx, doy]
    df = df.drop(columns=["y"])
    fl = df.select_dtypes("float64").columns
    df[fl] = df[fl].astype(np.float32)
    df.to_parquet(DATA_PROCESSED / "live_features.parquet", index=False)
    feats = [c for c in df.columns if c.startswith(("e_", "c_"))]
    print(df.shape, "features", len(feats), "missing share", round(float(df[feats].isna().mean().mean()), 4))
    print({f"y{h}": int(df[f"y{h}"].notna().sum()) for h in lf.HORIZONS})
    return 0


if __name__ == "__main__":
    sys.exit(main())
