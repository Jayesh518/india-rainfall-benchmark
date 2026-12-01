"""Schemas (pandera) for every source table, checked before anything is modelled.

Each schema states the column set, dtype and a physical range wide enough for any real Indian
value but narrow enough to catch unit mix-ups (kPa vs hPa, K vs degC, m vs mm) and fill values
(-999, 1e36). Ranges are deliberately loose; they guard against wrong data, not rare weather.
"""

from __future__ import annotations

import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema, Index


def _rng(lo: float, hi: float, nullable: bool = True) -> Column:
    return Column(float, Check.in_range(lo, hi), nullable=nullable, coerce=True)


#: D1 station rainfall (interim, long format). Label source: no NaN allowed.
D1 = DataFrameSchema(
    {
        "date": Column("datetime64[ns]", coerce=True),
        "station": Column(str),
        "rain_mm": _rng(0.0, 1500.0, nullable=False),  # India's 24 h record is ~1,168 mm
    },
    unique=["station", "date"],
    name="D1 IMD station rainfall",
)

#: D3 NASA POWER daily point series. PS is kPa, wind m/s.
D3 = DataFrameSchema(
    {
        "T2M": _rng(-45, 50), "T2M_MAX": _rng(-40, 55), "T2M_MIN": _rng(-50, 45),
        "RH2M": _rng(0, 100.5), "QV2M": _rng(0, 30), "PS": _rng(40, 110),
        "WS10M": _rng(0, 60), "WD10M": _rng(0, 360), "ALLSKY_SFC_SW_DWN": _rng(0, 45),
        "PRECTOTCORR": _rng(0, 1000),
    },
    index=Index("datetime64[ns]", unique=True, coerce=True),
    name="D3 POWER daily",
)

#: D3H NASA POWER hourly (UTC, hour-beginning stamps). SW in W/m2.
D3H = DataFrameSchema(
    {
        "T2M": _rng(-50, 55), "RH2M": _rng(0, 100.5), "QV2M": _rng(0, 30),
        "PS": _rng(40, 110), "WS10M": _rng(0, 70), "PRECTOTCORR": _rng(0, 300),
        "ALLSKY_SFC_SW_DWN": _rng(0, 1400),
    },
    index=Index("datetime64[ns]", unique=True, coerce=True),
    name="D3H POWER hourly",
)

#: D4H ERA5 hourly via Open-Meteo (UTC, precipitation = preceding hour). Pressure hPa, wind km/h.
D4H = DataFrameSchema(
    {
        "temperature_2m": _rng(-50, 55), "relative_humidity_2m": _rng(0, 100.5),
        "dew_point_2m": _rng(-60, 40), "surface_pressure": _rng(400, 1100),
        "pressure_msl": _rng(900, 1100), "cloud_cover": _rng(0, 100),
        "wind_speed_10m": _rng(0, 250), "precipitation": _rng(0, 300),
        "shortwave_radiation": _rng(0, 1400),
    },
    index=Index("datetime64[ns]", unique=True, coerce=True),
    name="D4H ERA5 hourly",
)

#: D2 IMDAA 6-hourly at stations (interim, long format). SI units: K, Pa, m, m/s, %.
D2 = DataFrameSchema(
    {
        "time": Column("datetime64[ns]", coerce=True),
        "station": Column(str),
        "APCP": _rng(0, 1000), "T2M": _rng(200, 335), "MSLP": _rng(90000, 110000),
        "U10": _rng(-60, 60), "V10": _rng(-60, 60),
        "RH850": _rng(0, 101), "RH750": _rng(0, 101), "RH500": _rng(0, 101),
        "TMP850": _rng(220, 330), "TMP500": _rng(210, 300),
        "HGT850": _rng(900, 1900), "HGT500": _rng(5000, 6100),
    },
    unique=["station", "time"],
    name="D2 IMDAA 6-hourly",
)

#: D5 monthly indices and daily OMI.
D5_MONTHLY = DataFrameSchema(
    {
        "month": Column("datetime64[ns]", unique=True, coerce=True),
        "nino34": _rng(-5, 5), "soi": _rng(-10, 10), "dmi": _rng(-4, 4),
    },
    name="D5 monthly indices",
)
D5_OMI = DataFrameSchema(
    {
        "date": Column("datetime64[ns]", unique=True, coerce=True),
        "omi_pc1": _rng(-6, 6), "omi_pc2": _rng(-6, 6), "omi_amp": _rng(0, 8),
    },
    name="D5 OMI",
)

SchemaError = pa.errors.SchemaErrors
