"""Stage 28 (Phase 1 gate): validate every acquired source against its schema and coverage plan.

For each source: schema (pandera, lazy so every failure is listed), station count, period, share
of missing values, and expected-vs-actual row counts (hourly sources must have every hour).
Exit code 1 if any check fails. Output: reports/results/phase1_validation.csv
"""

from __future__ import annotations

import sys

import pandas as pd

from indiarain.config import DATA_INTERIM, DATA_RAW, ROOT, STATIONS
from indiarain.data import schema

NAMES = sorted(s.name for s in STATIONS if s.name != "Port Blair")
OUT = ROOT / "reports" / "results"


def _check(name, frame, sch, stations, first, last, expected_rows):
    errors = ""
    try:
        sch.validate(frame, lazy=True)
    except schema.SchemaError as exc:
        fc = exc.failure_cases
        errors = "; ".join(f"{c}:{k}" for c, k in
                           fc[["column", "check"]].astype(str).drop_duplicates().head(6).to_numpy())
    num = frame.select_dtypes("number")
    row = {"source": name, "stations": stations, "first": str(first)[:10], "last": str(last)[:10],
           "rows": len(frame), "expected_rows": expected_rows,
           "missing_share": round(float(num.isna().mean().mean()), 5) if num.size else 0.0,
           "schema_errors": errors or "none"}
    row["ok"] = not errors and stations == len(NAMES) and (expected_rows in (None, len(frame)))
    print({k: row[k] for k in ("source", "stations", "first", "last", "rows", "expected_rows",
                               "missing_share", "ok")}, errors[:200], flush=True)
    return row


def _per_station(folder, sch, label, hourly_years=None):
    frames = []
    for f in sorted((DATA_RAW / folder).glob("*.parquet")):
        d = pd.read_parquet(f)
        d["_station"] = f.stem.rsplit("_", 1)[0] if hourly_years else f.stem
        frames.append(d)
    big = pd.concat(frames)
    stations = big["_station"].nunique()
    rows = []
    errs = []
    for st, d in big.groupby("_station"):
        d = d.drop(columns="_station").sort_index()
        try:
            sch.validate(d, lazy=True)
        except schema.SchemaError as exc:
            errs.append(f"{st}:{exc.failure_cases['column'].unique()[:3].tolist()}")
        rows.append(len(d))
    expected = None
    if hourly_years:
        hours = len(pd.date_range(f"{hourly_years[0]}-01-01", f"{hourly_years[1]}-12-31 23:00", freq="h"))
        expected = hours * stations
    first, last = big.index.min(), big.index.max()
    row = _check(label, big.drop(columns="_station").iloc[:0], sch, stations, first, last, None)
    row.update(rows=sum(rows), expected_rows=expected,
               missing_share=round(float(big.drop(columns="_station").isna().mean().mean()), 5),
               schema_errors="; ".join(errs[:6]) or "none")
    row["ok"] = not errs and stations == len(NAMES) and (expected is None or expected == sum(rows))
    print(label, "rows", sum(rows), "expected", expected, "errors", errs[:3], "ok", row["ok"], flush=True)
    return row


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    d1 = pd.read_parquet(DATA_INTERIM / "d1_station_rain.parquet")
    d1 = d1[d1["station"].isin(NAMES)]
    rows.append(_check("D1 IMD rainfall", d1, schema.D1, d1["station"].nunique(), d1["date"].min(),
                       d1["date"].max(), len(NAMES) * len(pd.date_range("1901-01-01", "2024-12-31"))))
    rows.append(_per_station("d3_power", schema.D3, "D3 POWER daily"))
    rows.append(_per_station("d3_power_hourly", schema.D3H, "D3H POWER hourly", (2001, 2024)))
    rows.append(_per_station("d4_era5_hourly", schema.D4H, "D4H ERA5 hourly", (2001, 2024)))
    d2 = pd.read_parquet(DATA_INTERIM / "d2_station_6h.parquet")
    n6 = len(pd.date_range("1990-01-01", "2020-12-31 18:00", freq="6h"))
    rows.append(_check("D2 IMDAA 6-hourly", d2, schema.D2, d2["station"].nunique(), d2["time"].min(),
                       d2["time"].max(), None))
    rows[-1]["note"] = f"{n6 * len(NAMES)} stamps expected for 1990-2020 (T2M runs to 2023)"
    m = pd.read_csv(DATA_RAW / "d5_indices" / "monthly.csv", parse_dates=["month"])
    o = pd.read_csv(DATA_RAW / "d5_indices" / "omi.csv", parse_dates=["date"])
    for label, frame, sch, col in (("D5 monthly indices", m, schema.D5_MONTHLY, "month"),
                                   ("D5 OMI", o, schema.D5_OMI, "date")):
        r = _check(label, frame, sch, len(NAMES), frame[col].min(), frame[col].max(), None)
        r["stations"] = "n/a (global)"
        r["ok"] = r["schema_errors"] == "none"
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "phase1_validation.csv", index=False)
    print(out[["source", "stations", "first", "last", "rows", "expected_rows", "missing_share",
               "ok"]].to_string(index=False))
    return 0 if out["ok"].all() else 1


if __name__ == "__main__":
    sys.exit(main())
