"""Rain-history, calendar, static, regional and teleconnection features (set R).

Row date ``t``: IMD rain of day t (closed 08:30 IST on t) is the newest observation allowed.
Everything uses data up to t only; climatological normals come from a fixed 1951-2000 period.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from indiarain.config import RAINY_DAY_MM, STATIONS

NORMAL_YEARS = (1951, 2000)
LAGS = (0, 1, 2, 3, 4, 5, 6, 13, 29)
WINDOWS = (3, 7, 14, 30, 90)
INDICES = ("nino34", "soi", "dmi")


def _spell(flag: np.ndarray, cap: int = 90) -> np.ndarray:
    """Length of the current run of True values ending at each position."""
    out = np.zeros(len(flag))
    c = 0
    for i, v in enumerate(flag):
        c = min(c + 1, cap) if v else 0
        out[i] = c
    return out


def station_history(g: pd.DataFrame) -> pd.DataFrame:
    """``g``: one station, columns date and rain_mm, complete daily series."""
    g = g.sort_values("date").reset_index(drop=True)
    r = g["rain_mm"]
    wet = (r >= RAINY_DAY_MM).astype(float).where(r.notna())
    cols: dict[str, object] = {"date": g["date"]}
    for k in LAGS:
        cols[f"r_lag{k}"] = r.shift(k)
        cols[f"r_wet_lag{k}"] = wet.shift(k)
    for w in WINDOWS:
        roll = r.rolling(w, min_periods=w)
        cols[f"r_sum{w}"] = roll.sum()
        cols[f"r_max{w}"] = roll.max()
        cols[f"r_wetfrac{w}"] = wet.rolling(w, min_periods=w).mean()
    cols["r_std7"] = r.rolling(7, min_periods=7).std()
    cols["r_std30"] = r.rolling(30, min_periods=30).std()
    cols["r_dryspell"] = _spell((wet == 0).to_numpy())
    cols["r_wetspell"] = _spell((wet == 1).to_numpy())

    year, doy = g["date"].dt.year, np.minimum(g["date"].dt.dayofyear, 365)
    ref = g[(year >= NORMAL_YEARS[0]) & (year <= NORMAL_YEARS[1])]
    normal = ref.groupby(np.minimum(ref["date"].dt.dayofyear, 365))["rain_mm"].mean()
    normal = pd.concat([normal.iloc[-15:], normal, normal.iloc[:15]]).rolling(31, center=True).mean()
    expected = doy.map(normal.iloc[15:-15])
    # rainfall since 1 June and its departure from normal (monsoon progress)
    season_year = year.where(g["date"].dt.month >= 6, year - 1)
    since = r.fillna(0).groupby(season_year).cumsum()
    cols["r_since_june"] = since
    cols["r_since_june_anom"] = since - expected.fillna(0).groupby(season_year).cumsum()
    cols["r_anom30"] = r.rolling(30, min_periods=30).sum() - expected.rolling(30, min_periods=30).sum()
    cols["c_normal"] = expected
    return pd.DataFrame(cols)


def regional(cmz_anom: pd.Series) -> pd.DataFrame:
    """Core-monsoon-zone state up to day t (``cmz_anom`` indexed by date, standardised)."""
    s = cmz_anom.sort_index()
    out = pd.DataFrame({"g_cmz": s, "g_cmz3": s.rolling(3).mean(), "g_cmz7": s.rolling(7).mean()})
    out["g_active3"] = (s > 1.0).astype(float).rolling(3).min()
    out["g_break3"] = (s < -1.0).astype(float).rolling(3).min()
    return out.rename_axis("date").reset_index()


def neighbours(rain: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    """Day-t rain at nearby stations. ``rain``: date x station matrix."""
    meta = {s.name: s for s in STATIONS if s.name in rain.columns}
    everywhere = rain.mean(axis=1)
    wet_everywhere = (rain >= RAINY_DAY_MM).mean(axis=1)
    out = []
    for name, s in meta.items():
        dist = {
            o: float(np.hypot(m.lat - s.lat, (m.lon - s.lon) * np.cos(np.radians(s.lat))))
            for o, m in meta.items()
            if o != name
        }
        order = sorted(dist, key=lambda o: dist[o])
        near = order[:k]
        west = [o for o in order if meta[o].lon < s.lon - 0.5][:k] or near
        out.append(
            pd.DataFrame(
                {
                    "date": rain.index,
                    "station": name,
                    "g_near_mean": rain[near].mean(axis=1).to_numpy(),
                    "g_near_wet": (rain[near] >= RAINY_DAY_MM).mean(axis=1).to_numpy(),
                    "g_west_mean": rain[west].mean(axis=1).to_numpy(),
                    "g_india_mean": everywhere.to_numpy(),
                    "g_india_wetfrac": wet_everywhere.to_numpy(),
                }
            )
        )
    return pd.concat(out, ignore_index=True)


def calendar_static(df: pd.DataFrame) -> pd.DataFrame:
    """Adds c_ columns to a frame with date and station."""
    meta = {s.name: s for s in STATIONS if s.name != "Port Blair"}
    zones = sorted({s.zone for s in meta.values()})
    ang = 2 * np.pi * df["date"].dt.dayofyear / 365.25
    new = pd.DataFrame(
        {
            "c_doy_sin": np.sin(ang),
            "c_doy_cos": np.cos(ang),
            "c_doy_sin2": np.sin(2 * ang),
            "c_doy_cos2": np.cos(2 * ang),
            "c_month": df["date"].dt.month,
            "c_jjas": df["date"].dt.month.isin([6, 7, 8, 9]).astype(float),
            "c_ond": df["date"].dt.month.isin([10, 11, 12]).astype(float),
            "c_lat": df["station"].map(lambda n: meta[n].lat),
            "c_lon": df["station"].map(lambda n: meta[n].lon),
            "c_zone": df["station"].map(lambda n: zones.index(meta[n].zone)),
            "c_station": df["station"].map({n: i for i, n in enumerate(sorted(meta))}),
        },
        index=df.index,
    )
    return pd.concat([df, new], axis=1)


def previous_month(dates: pd.Series, monthly: pd.DataFrame) -> pd.DataFrame:
    """Index values of the month before each date (published after month end)."""
    table = monthly.set_index("month")
    prev = dates.dt.to_period("M").sub(1).dt.to_timestamp()
    return pd.DataFrame({f"t_{c}": prev.map(table[c]).to_numpy() for c in INDICES}, index=dates.index)
