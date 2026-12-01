"""Daily reanalysis features cut at a fixed UTC information cut-off.

A feature row dated ``t`` is issued at 03 UTC (08:30 IST) on day ``t``. Each hourly window is 24 h
long and its first stamp is ``t + START_H`` hours (negative). See conf/protocol.yaml.

cut21 (primary): data up to 21 UTC on t-1, before any assimilation window that reaches the target.
late           : data up to 02 UTC on t; sensitivity only (ERA5 4D-Var and the POWER gauge
                 correction can carry information from inside the target window).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: First stamp in hours relative to 00 UTC of the row date t.
#: ERA5 stamps are instants / preceding-hour sums; POWER stamps are hour-beginning.
START_H = {
    ("era5", "cut21"): -26,  # 22Z(t-2) .. 21Z(t-1)
    ("power", "cut21"): -27,  # 21Z(t-2) .. 20Z(t-1), i.e. data up to 21:00
    ("era5", "late"): -21,  # 03Z(t-1) .. 02Z(t)
    ("power", "late"): -21,
}

ERA5_COLS = {
    "temperature_2m": "T",
    "relative_humidity_2m": "RH",
    "dew_point_2m": "TD",
    "surface_pressure": "PS",
    "pressure_msl": "MSL",
    "cloud_cover": "CLD",
    "wind_speed_10m": "WS",
    "precipitation": "RAIN",
    "shortwave_radiation": "SW",
}
POWER_COLS = {
    "T2M": "T",
    "RH2M": "RH",
    "QV2M": "QV",
    "PS": "PS",
    "WS10M": "WS",
    "PRECTOTCORR": "RAIN",
    "ALLSKY_SFC_SW_DWN": "SW",
}


def vpd_kpa(temp_c: pd.Series, rh: pd.Series) -> pd.Series:
    """Vapour-pressure deficit (kPa), Tetens saturation pressure."""
    es = 0.6108 * np.exp(17.27 * temp_c / (temp_c + 237.3))
    return es * (1.0 - rh / 100.0)


def _tendencies(out: pd.DataFrame, cols: tuple[str, ...]) -> pd.DataFrame:
    """Day-on-day change, only across consecutive days of one station."""
    out = out.sort_values(["station", "date"]).reset_index(drop=True)
    consecutive = out.groupby("station")["date"].diff() == pd.Timedelta(days=1)
    for v in [c for c in cols if c in out]:
        out[f"{v}_tend"] = (out[v] - out.groupby("station")[v].shift(1)).where(consecutive)
    return out


def daily_windows(hourly: pd.DataFrame, source: str, variant: str) -> pd.DataFrame:
    """``hourly`` has columns station, time and the source variables.

    Returns one row per (station, date=t), complete 24-stamp windows only.
    """
    names = ERA5_COLS if source == "era5" else POWER_COLS
    h = hourly.rename(columns=names)
    shifted = h["time"] - pd.Timedelta(hours=START_H[(source, variant)])
    h = h.assign(date=shifted.dt.floor("D"), pos=shifted.dt.hour)
    h["VPD"] = vpd_kpa(h["T"], h["RH"])
    h["WET"] = (h["RAIN"] > 0.1).astype(float)
    g = h.groupby(["station", "date"], sort=True)
    present = g["T"].count()
    out = pd.DataFrame(index=present.index)
    out["rain_sum"] = g["RAIN"].sum()
    out["rain_max1h"] = g["RAIN"].max()
    out["rain_hours"] = g["WET"].sum()
    for v in ("T", "RH", "TD", "QV", "PS", "MSL", "CLD", "WS", "SW", "VPD"):
        if v in h:
            out[f"{v}_mean"] = g[v].mean()
    out["T_max"], out["T_min"] = g["T"].max(), g["T"].min()
    out["T_range"] = out["T_max"] - out["T_min"]
    out["RH_max"], out["WS_max"] = g["RH"].max(), g["WS"].max()
    pcol = "MSL" if "MSL" in h else "PS"
    out["P_change24"] = g[pcol].last() - g[pcol].first()

    last6 = h[h["pos"] >= 18].groupby(["station", "date"], sort=True)
    out["rain_last6"] = last6["RAIN"].sum()
    for v in ("RH", "TD", "QV", "CLD", "T", "VPD"):
        if v in h:
            out[f"{v}_last6"] = last6[v].mean()
    out["P_change6"] = last6[pcol].last() - last6[pcol].first()
    out = out[present == 24].reset_index()
    return _tendencies(out, ("RH_mean", "PS_mean", "T_mean", "TD_mean", "QV_mean", "CLD_mean"))


def imdaa_daily(six_hourly: pd.DataFrame, variant: str) -> pd.DataFrame:
    """IMDAA 6-hourly (station, time, ...) to daily features for row date t.

    cut21: stamps 00, 06, 12, 18 UTC of day t-1.
    late : stamps 06, 12, 18 UTC of t-1 and 00 UTC of t (state only; the 00 UTC APCP is dropped
           because it may be a forward accumulation).
    """
    d = six_hourly.copy()
    offset = {"cut21": -24, "late": -18}[variant]
    d["date"] = (d["time"] - pd.Timedelta(hours=offset)).dt.floor("D")
    d["wspd10"] = np.hypot(d["U10"], d["V10"])
    d["wspd850"] = np.hypot(d["UGRD850"], d["VGRD850"])
    d["wspd200"] = np.hypot(d["UGRD200"], d["VGRD200"])
    d["shear"] = np.hypot(d["UGRD200"] - d["UGRD850"], d["VGRD200"] - d["VGRD850"])
    d["thick"] = d["HGT500"] - d["HGT850"]
    d["lapse"] = d["TMP850"] - d["TMP500"]
    d["rh_mid"] = d[["RH850", "RH750", "RH500"]].mean(axis=1)
    d["mflux_u"] = d["UGRD850"] * d["RH850"]
    d["mflux_v"] = d["VGRD850"] * d["RH850"]
    g = d.groupby(["station", "date"], sort=True)
    n = g["T2M"].count()
    cols = [
        "T2M", "MSLP", "RH850", "RH750", "RH500", "rh_mid", "TMP850", "TMP500", "HGT850",
        "HGT500", "UGRD850", "VGRD850", "UGRD200", "VGRD200", "wspd10", "wspd850", "wspd200",
        "shear", "thick", "lapse", "mflux_u", "mflux_v",
    ]
    out = g[cols].mean()
    rain = d if variant == "cut21" else d[d["time"].dt.hour != 0]
    rg = rain.groupby(["station", "date"])["APCP"]
    out["APCP"], out["APCP_max6h"] = rg.sum(), rg.max()
    out["MSLP_change"] = g["MSLP"].last() - g["MSLP"].first()
    out["rh_mid_last"] = g["rh_mid"].last()
    out = out[n == 4].reset_index()
    return _tendencies(out, ("MSLP", "rh_mid", "HGT500"))
