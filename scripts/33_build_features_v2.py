"""Stage 33 (Phase 3): the frozen modelling table, 2001-2024, 34 stations.

Prefixes: r_ rain history, c_ calendar/static, g_ regional IMD state, t_ teleconnection,
e_ ERA5, p_ POWER, i_ IMDAA (cut at 21 UTC, protocol primary); le_/lp_/li_ the 'late'
sensitivity versions. Target y = IMD rain on t+1 >= 2.5 mm; y_mm its amount.
Output: data/processed/features_v2.parquet
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from indiarain.config import DATA_INTERIM, DATA_PROCESSED, DATA_RAW, RAINY_DAY_MM, ROOT, STATIONS
from indiarain.features import history, windows

NAMES = [s.name for s in STATIONS if s.name != "Port Blair"]
PREFIXES = ("r_", "c_", "g_", "t_", "e_", "p_", "i_", "le_", "lp_", "li_")


def _hourly(folder: str) -> pd.DataFrame:
    frames = []
    for f in sorted((DATA_RAW / folder).glob("*.parquet")):
        d = pd.read_parquet(f).reset_index()
        d["station"] = f.stem.rsplit("_", 1)[0].replace("_", " ")
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def _prefix(df: pd.DataFrame, p: str) -> pd.DataFrame:
    return df.rename(columns={c: p + c for c in df.columns if c not in ("station", "date")})


def main() -> int:
    rain = pd.read_parquet(DATA_INTERIM / "d1_station_rain.parquet")
    rain["date"] = pd.to_datetime(rain["date"])
    rain = rain[rain["station"].isin(NAMES)].sort_values(["station", "date"])

    parts = []
    for st, g in rain.groupby("station"):
        h = history.station_history(g[["date", "rain_mm"]])
        h["station"] = st
        h["y_mm"] = g["rain_mm"].shift(-1).to_numpy()
        parts.append(h)
    df = pd.concat(parts, ignore_index=True)
    df = df[(df["date"] >= "2001-01-01") & (df["date"] <= "2024-12-31")]
    df["y"] = (df["y_mm"] >= RAINY_DAY_MM).astype(float).where(df["y_mm"].notna())

    cmz = pd.read_csv(ROOT / "reports" / "eda" / "cmz_daily_index.csv", parse_dates=["date"])
    df = df.merge(history.regional(cmz.set_index("date")["std_anom"]), on="date", how="left")
    wide = rain.pivot(index="date", columns="station", values="rain_mm")
    df = df.merge(history.neighbours(wide), on=["date", "station"], how="left")
    df = history.calendar_static(df.reset_index(drop=True))
    monthly = pd.read_csv(DATA_RAW / "d5_indices" / "monthly.csv", parse_dates=["month"])
    df = pd.concat([df, history.previous_month(df["date"], monthly)], axis=1)

    for source, folder, p in (("era5", "d4_era5_hourly", "e_"), ("power", "d3_power_hourly", "p_")):
        h = _hourly(folder)
        for variant, pre in (("cut21", p), ("late", "l" + p)):
            w = windows.daily_windows(h, source, variant)
            df = df.merge(_prefix(w, pre), on=["station", "date"], how="left")
        print(source, "done", flush=True)
    six = pd.read_parquet(DATA_INTERIM / "d2_station_6h.parquet")
    six = six[six["time"] <= "2021-01-01"]
    for variant, pre in (("cut21", "i_"), ("late", "li_")):
        w = windows.imdaa_daily(six, variant)
        w = w[w["date"] <= "2020-12-31"]
        df = df.merge(_prefix(w, pre), on=["station", "date"], how="left")

    df = df.sort_values(["station", "date"]).reset_index(drop=True)
    floats = df.select_dtypes("float64").columns.difference(["y", "y_mm"])
    df = df.astype(dict.fromkeys(floats, np.float32))
    df.to_parquet(DATA_PROCESSED / "features_v2.parquet", index=False)

    groups = {p: [c for c in df.columns if c.startswith(p)] for p in PREFIXES}
    print(df.shape, {k: len(v) for k, v in groups.items()})
    after = df["date"] >= "2001-01-04"
    miss = {}
    for k, cols in groups.items():
        mask = after & (df["date"] <= "2020-12-31") if "i_" in k else after
        miss[k] = round(float(df.loc[mask, cols].isna().mean().mean()), 5)
    print("missing share:", miss)
    print("rain rate", round(float(df["y"].mean()), 4), "rows with y", int(df["y"].notna().sum()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
