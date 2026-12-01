"""Stage 30 (Phase 2): monsoon active and break spells from the IMD grid, 1901-2024.

Follows Rajeevan, Gadgil and Bhate (2010, J. Earth Syst. Sci. 119:229-247): average daily rainfall
over the core monsoon zone (CMZ), standardise it against the day-of-year normal, and call
July-August days with anomaly > +1 sd ACTIVE and < -1 sd BREAK when they last >= 3 consecutive
days. DEVIATION: the CMZ polygon of the paper is approximated by the land cells of the box
18-28 N, 69-88 E (it covers the paper's zone but adds some area at the edges); normals and sd
come from 1951-2000 and are smoothed with a 15-day running mean.
Outputs: reports/eda/cmz_daily_index.csv, active_break_spells.csv, active_break_by_year.csv,
         active_break_by_year.png
"""

from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from indiarain.config import ROOT
from indiarain.data.d1_imd import load_year_array

OUT = ROOT / "reports" / "eda"
BOX = (18.0, 28.0, 69.0, 88.0)


def spells(flag: pd.Series, min_len: int = 3) -> list[tuple[pd.Timestamp, pd.Timestamp, int]]:
    out, start, prev = [], None, None
    for day, on in flag.items():
        if on and start is None:
            start = day
        if start is not None and (not on or (prev is not None and (day - prev).days > 1)):
            end = prev
            n = (end - start).days + 1
            if n >= min_len:
                out.append((start, end, n))
            start = day if on else None
        prev = day
    if start is not None and (prev - start).days + 1 >= min_len:
        out.append((start, prev, (prev - start).days + 1))
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    series = []
    for year in range(1901, 2025):
        arr, lat, lon, time = load_year_array(year)
        la = (lat >= BOX[0]) & (lat <= BOX[1])
        lo = (lon >= BOX[2]) & (lon <= BOX[3])
        sub = arr[:, la][:, :, lo]
        series.append(pd.Series(np.nanmean(sub.reshape(len(time), -1), axis=1), index=time))
    cmz = pd.concat(series).rename("cmz_mm")
    doy = cmz.index.day_of_year.where(~((cmz.index.month == 12) & (cmz.index.day == 31)), 365)
    doy = np.minimum(doy, 365)
    base = cmz[(cmz.index.year >= 1951) & (cmz.index.year <= 2000)]
    bdoy = np.minimum(base.index.day_of_year, 365)
    mean = base.groupby(bdoy).mean()
    sd = base.groupby(bdoy).std()
    roll = lambda s: pd.concat([s.iloc[-7:], s, s.iloc[:7]]).rolling(15, center=True).mean().iloc[7:-7]  # noqa: E731
    mean, sd = roll(mean), roll(sd)
    anom = (cmz - mean.reindex(doy).to_numpy()) / sd.reindex(doy).to_numpy()
    idx = pd.DataFrame({"cmz_mm": cmz, "std_anom": anom})
    idx.round(4).to_csv(OUT / "cmz_daily_index.csv", index_label="date")

    rows = []
    for year in range(1901, 2025):
        ja = anom[(anom.index.year == year) & anom.index.month.isin([7, 8])]
        for kind, flag in (("active", ja > 1.0), ("break", ja < -1.0)):
            for a, b, n in spells(flag):
                rows.append({"year": year, "kind": kind, "start": a.date(), "end": b.date(), "days": n})
    sp = pd.DataFrame(rows)
    sp.to_csv(OUT / "active_break_spells.csv", index=False)
    by = sp.pivot_table(index="year", columns="kind", values="days", aggfunc="sum").fillna(0)
    by = by.reindex(range(1901, 2025), fill_value=0)
    ja_total = cmz[cmz.index.month.isin([7, 8])].groupby(cmz[cmz.index.month.isin([7, 8])].index.year).mean()
    by["ja_cmz_mean_mm"] = ja_total.round(2)
    by.to_csv(OUT / "active_break_by_year.csv")

    print("spells:", sp.groupby("kind")["days"].agg(["count", "mean", "max"]).round(1).to_dict())
    print("break days vs JA rain r =", round(by["break"].corr(by["ja_cmz_mean_mm"]), 3),
          "| active days vs JA rain r =", round(by["active"].corr(by["ja_cmz_mean_mm"]), 3))
    for y in (1972, 1979, 1987, 2002, 2009, 2014, 2015):
        s = sp[(sp.year == y) & (sp.kind == "break")]
        print(y, "break days", int(s["days"].sum()), s[["start", "end"]].astype(str).values.tolist()[:3])
    print("decade mean break/active days:\n", by[["break", "active"]].groupby(by.index // 10 * 10).mean().round(1).T.to_string())

    fig, ax = plt.subplots(figsize=(13, 4))
    ax.bar(by.index, by["active"], color="tab:blue", label="active days")
    ax.bar(by.index, -by["break"], color="tab:red", label="break days")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("days in July-August")
    ax.set_title("Monsoon active (up) and break (down) days, core monsoon zone (approx.), IMD 0.25 deg")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "active_break_by_year.png", dpi=130)
    return 0


if __name__ == "__main__":
    sys.exit(main())
