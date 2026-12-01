"""Leakage tests for the Phase 3 features: nothing after the information cut-off may be used."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from indiarain.features import history, windows

T = pd.Timestamp("2010-07-10")  # the row date used by every test


def _hourly(source: str, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    time = pd.date_range("2010-07-01", "2010-07-14 23:00", freq="h")
    names = windows.ERA5_COLS if source == "era5" else windows.POWER_COLS
    data = {c: rng.uniform(10, 20, len(time)) for c in names}
    return pd.DataFrame({"station": "Delhi", "time": time, **data})


def _row(df: pd.DataFrame) -> pd.Series:
    return df[df["date"] == T].drop(columns=["station", "date"]).iloc[0].astype(float)


def _corrupt_after(h: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    out = h.copy()
    values = out.columns.difference(["station", "time"])
    out.loc[out["time"] > cutoff, values] = 999.0
    return out


@pytest.mark.parametrize(
    ("source", "variant", "last_stamp"),
    [
        ("era5", "cut21", T - pd.Timedelta(hours=3)),  # 21 UTC on t-1
        ("power", "cut21", T - pd.Timedelta(hours=4)),  # stamp 20Z covers 20-21 UTC
        ("era5", "late", T + pd.Timedelta(hours=2)),
        ("power", "late", T + pd.Timedelta(hours=2)),
    ],
)
def test_window_ends_exactly_at_cutoff(source, variant, last_stamp):
    h = _hourly(source)
    base = _row(windows.daily_windows(h, source, variant))
    after = _row(windows.daily_windows(_corrupt_after(h, last_stamp), source, variant))
    pd.testing.assert_series_equal(base, after)
    # the last allowed stamp must matter, otherwise the window is shorter than claimed
    seen = _row(windows.daily_windows(_corrupt_after(h, last_stamp - pd.Timedelta(hours=1)), source, variant))
    assert not np.allclose(base.fillna(0), seen.fillna(0))


def test_primary_cutoff_precedes_target_window_by_six_hours():
    """The IMD target window opens 03 UTC on t; primary ERA5 data stop at 21 UTC on t-1."""
    last = pd.Timedelta(hours=windows.START_H[("era5", "cut21")] + 23)
    assert last == pd.Timedelta(hours=-3)


def test_incomplete_window_is_dropped():
    h = _hourly("era5")
    h = h[h["time"] != T - pd.Timedelta(hours=10)]
    assert T not in set(windows.daily_windows(h, "era5", "cut21")["date"])


def _six_hourly() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    time = pd.date_range("2010-07-01", "2010-07-14 18:00", freq="6h")
    cols = ["APCP", "T2M", "MSLP", "U10", "V10", "RH850", "RH750", "RH500", "TMP850", "TMP500",
            "HGT850", "HGT500", "UGRD850", "VGRD850", "UGRD200", "VGRD200"]
    return pd.DataFrame({"station": "Delhi", "time": time, **{c: rng.uniform(1, 9, len(time)) for c in cols}})


def test_imdaa_primary_uses_nothing_after_18utc_of_previous_day():
    d = _six_hourly()
    base = _row(windows.imdaa_daily(d, "cut21"))
    after = _row(windows.imdaa_daily(_corrupt_after(d, T - pd.Timedelta(hours=6)), "cut21"))
    pd.testing.assert_series_equal(base, after)


def test_imdaa_late_ignores_00utc_precipitation_of_row_date():
    d = _six_hourly()
    mod = d.copy()
    mod.loc[mod["time"] == T, "APCP"] = 999.0
    assert _row(windows.imdaa_daily(d, "late"))["APCP"] == _row(windows.imdaa_daily(mod, "late"))["APCP"]


def _rain() -> pd.DataFrame:
    rng = np.random.default_rng(2)
    date = pd.date_range("1951-01-01", "2012-12-31")
    return pd.DataFrame({"date": date, "rain_mm": rng.gamma(0.3, 8, len(date))})


def test_history_ignores_future_rain():
    g = _rain()
    mod = g.copy()
    mod.loc[mod["date"] > T, "rain_mm"] = 999.0
    a, b = history.station_history(g), history.station_history(mod)
    pd.testing.assert_series_equal(a[a["date"] == T].iloc[0], b[b["date"] == T].iloc[0])


def test_regional_and_neighbours_ignore_future():
    date = pd.date_range("2010-07-01", "2010-07-14")
    s = pd.Series(np.linspace(-2, 2, len(date)), index=date)
    mod = s.copy()
    mod[mod.index > T] = 9.0
    a, b = history.regional(s), history.regional(mod)
    pd.testing.assert_series_equal(a[a["date"] == T].iloc[0], b[b["date"] == T].iloc[0])

    wide = pd.DataFrame(1.0, index=date, columns=["Delhi", "Jaipur", "Mumbai", "Pune", "Lucknow"])
    wide.index.name = "date"
    future = wide.copy()
    future[future.index > T] = 500.0
    a, b = history.neighbours(wide), history.neighbours(future)
    pd.testing.assert_frame_equal(a[a["date"] == T], b[b["date"] == T])


def test_monthly_index_comes_from_previous_month():
    monthly = pd.DataFrame({"month": pd.date_range("2010-05-01", periods=4, freq="MS")})
    for c in history.INDICES:
        monthly[c] = [5.0, 6.0, 7.0, 8.0]
    out = history.previous_month(pd.Series([T]), monthly)
    assert out.iloc[0].tolist() == [6.0, 6.0, 6.0]  # June value for a July date
