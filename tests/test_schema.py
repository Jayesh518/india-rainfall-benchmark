"""Schema checks catch unit mix-ups, fill values and duplicate keys."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from indiarain.data import schema


def _d1(rain):
    return pd.DataFrame({"date": pd.date_range("2020-01-01", periods=len(rain)),
                         "station": "Mumbai", "rain_mm": rain})


def test_d1_valid_passes():
    schema.D1.validate(_d1([0.0, 12.5, 300.0]), lazy=True)


@pytest.mark.parametrize("bad", [-999.0, -0.1, 5000.0, np.nan])
def test_d1_rejects_fill_negative_huge_and_missing(bad):
    with pytest.raises(schema.SchemaError):
        schema.D1.validate(_d1([0.0, bad]), lazy=True)


def test_d1_rejects_duplicate_station_day():
    df = pd.concat([_d1([1.0]), _d1([2.0])], ignore_index=True)
    with pytest.raises(schema.SchemaError):
        schema.D1.validate(df, lazy=True)


def _hourly(**over):
    idx = pd.date_range("2020-07-01", periods=3, freq="h", name="time")
    base = {"temperature_2m": 28.0, "relative_humidity_2m": 85.0, "dew_point_2m": 25.0,
            "surface_pressure": 1001.0, "pressure_msl": 1003.0, "cloud_cover": 90.0,
            "wind_speed_10m": 15.0, "precipitation": 2.0, "shortwave_radiation": 300.0}
    base.update(over)
    return pd.DataFrame(base, index=idx)


def test_era5_hourly_valid_passes():
    schema.D4H.validate(_hourly(), lazy=True)


def test_era5_pressure_in_kpa_is_caught():
    """POWER reports kPa, ERA5 hPa: a mixed-up column must fail."""
    with pytest.raises(schema.SchemaError):
        schema.D4H.validate(_hourly(surface_pressure=100.1), lazy=True)


def test_power_pressure_in_hpa_is_caught():
    idx = pd.date_range("2020-07-01", periods=2, freq="h", name="time")
    df = pd.DataFrame({"T2M": 28.0, "RH2M": 80.0, "QV2M": 18.0, "PS": 1001.0, "WS10M": 3.0,
                       "PRECTOTCORR": 0.5, "ALLSKY_SFC_SW_DWN": 200.0}, index=idx)
    with pytest.raises(schema.SchemaError):
        schema.D3H.validate(df, lazy=True)


def test_kelvin_vs_celsius_is_caught_for_imdaa():
    df = pd.DataFrame({"time": pd.to_datetime(["2020-07-01"]), "station": ["Pune"],
                       "APCP": [1.0], "T2M": [28.0], "MSLP": [100500.0], "U10": [1.0],
                       "V10": [1.0], "RH850": [80.0], "RH750": [70.0], "RH500": [50.0],
                       "TMP850": [290.0], "TMP500": [265.0], "HGT850": [1500.0], "HGT500": [5850.0]})
    with pytest.raises(schema.SchemaError):
        schema.D2.validate(df, lazy=True)
