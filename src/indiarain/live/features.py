"""Live-compatible features (Phase 16): only what a free weather API gives at forecast time.

The same function builds the training table (from the ERA5 hourly files on disk) and the live
row (from Open-Meteo hourly data), so training and serving cannot drift apart in code.

A row dated ``t`` is issued at 03 UTC on day ``t`` using ERA5-type data up to 21 UTC on ``t-1``
(protocol cut21). ``horizon h`` forecasts the IMD day ``t+h`` (the 24 h from 03 UTC of ``t+h-1``),
so h=1 is the main benchmark's next-day target.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from indiarain.config import STATIONS
from indiarain.features import windows

HORIZONS = (1, 2, 3, 4, 5)
#: Daily window variables that get lags 1..6 days back.
LAG_VARS = ("rain_sum", "rain_hours", "T_mean", "RH_mean", "TD_mean", "MSL_mean", "CLD_mean", "WS_mean",
            "SW_mean", "VPD_mean", "P_change24")
MAX_LAG = 6
_META = {s.name: s for s in STATIONS if s.name != "Port Blair"}
_ZONES = sorted({s.zone for s in _META.values()})
STATION_CODE = {n: i for i, n in enumerate(sorted(_META))}


def daily_table(hourly: pd.DataFrame) -> pd.DataFrame:
    """``hourly`` (station, time, nine ERA5 variables) to one row per (station, date) of
    cut21 windows with ``e_`` prefixes, then lags and multi-day aggregates."""
    w = windows.daily_windows(hourly, "era5", "cut21")
    w = w.rename(columns={c: "e_" + c for c in w.columns if c not in ("station", "date")})
    w = w.sort_values(["station", "date"]).reset_index(drop=True)
    out = [w]
    lagged = {}
    for v in LAG_VARS:
        col = "e_" + v
        for k in range(1, MAX_LAG + 1):
            # lag k means the window k days earlier; only across consecutive calendar days
            s = w.groupby("station")[col].shift(k)
            ok = (w["date"] - w.groupby("station")["date"].shift(k)) == pd.Timedelta(days=k)
            lagged[f"e_{v}_l{k}"] = s.where(ok)
    lag = pd.DataFrame(lagged)
    out.append(lag)
    full = pd.concat(out, axis=1)
    rain = ["e_rain_sum"] + [f"e_rain_sum_l{k}" for k in range(1, MAX_LAG + 1)]
    full["e_rain_3d"] = full[rain[:3]].sum(axis=1, min_count=3)
    full["e_rain_7d"] = full[rain].sum(axis=1, min_count=7)
    full["e_rain_max7d"] = full[rain].max(axis=1)
    full["e_wetdays7d"] = (full[rain] >= 2.5).sum(axis=1).where(full[rain].notna().all(axis=1))
    for v in ("RH_mean", "CLD_mean", "TD_mean", "MSL_mean"):
        cols = ["e_" + v] + [f"e_{v}_l{k}" for k in range(1, 4)]
        full[f"e_{v}_3d"] = full[cols].mean(axis=1)
    full["e_MSL_trend3"] = full["e_MSL_mean"] - full["e_MSL_mean_l3"]
    full["e_TD_trend3"] = full["e_TD_mean"] - full["e_TD_mean_l3"]
    dry = (full[rain] < 0.1).to_numpy()
    spell = np.zeros(len(full))
    for j in range(MAX_LAG + 1):
        spell += np.where(dry[:, : j + 1].all(axis=1), 1, 0)
    full["e_dryspell"] = spell
    return full


def calendar(df: pd.DataFrame, offset_days: int = 0) -> pd.DataFrame:
    """Calendar and static columns for the TARGET date (row date + offset)."""
    d = df["date"] + pd.Timedelta(days=offset_days)
    ang = 2 * np.pi * d.dt.dayofyear / 365.25
    return pd.DataFrame({
        "c_doy_sin": np.sin(ang), "c_doy_cos": np.cos(ang), "c_doy_sin2": np.sin(2 * ang),
        "c_doy_cos2": np.cos(2 * ang), "c_month": d.dt.month, "c_jjas": d.dt.month.isin([6, 7, 8, 9]).astype(float),
        "c_ond": d.dt.month.isin([10, 11, 12]).astype(float),
        "c_lat": df["station"].map(lambda n: _META[n].lat), "c_lon": df["station"].map(lambda n: _META[n].lon),
        "c_zone": df["station"].map(lambda n: _ZONES.index(_META[n].zone)),
        "c_station": df["station"].map(STATION_CODE),
    }, index=df.index)


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith(("e_", "c_"))]
