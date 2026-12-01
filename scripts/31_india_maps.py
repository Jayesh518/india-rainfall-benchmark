"""Stage 31 (Phase 2): India maps of climate, predictability and source agreement per station.

Outline from the IMD 0.25 deg grid itself (cells with data = Indian land), so no external
shapefile is needed. Panels: mean annual rainfall; rainy-day share; Brier skill of the Markov
chain (rain persistence) and of first-pass LightGBM against station-month climatology
(lagged design, test 2015-2024, from stage 08); wet-day HSS of ERA5 against IMD (stage 29).
Output: reports/eda/india_maps.png, india_maps.csv
"""

from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from indiarain.config import DATA_INTERIM, RAINY_DAY_MM, ROOT, STATIONS
from indiarain.data.d1_imd import load_year_array

EDA = ROOT / "reports" / "eda"
RES = ROOT / "reports" / "results"


def _markov_bss() -> pd.Series:
    """Per-station Brier skill of a station-month first-order Markov chain vs station-month
    climatology; train 1981-2009, test 2015-2024 (same split as stage 08)."""
    d = pd.read_parquet(DATA_INTERIM / "d1_station_rain.parquet")
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values(["station", "date"])
    d["wet"] = (d["rain_mm"] >= RAINY_DAY_MM).astype(int)
    d["y"] = d.groupby("station")["wet"].shift(-1)
    d["month"] = d["date"].dt.month
    d = d.dropna(subset=["y"])
    yr = d["date"].dt.year
    tr, te = d[(yr >= 1981) & (yr <= 2009)], d[(yr >= 2015) & (yr <= 2024)].copy()
    clim = tr.groupby(["station", "month"])["y"].mean().rename("pc")
    mk = tr.groupby(["station", "month", "wet"])["y"].mean().rename("pm")
    te = te.join(clim, on=["station", "month"]).join(mk, on=["station", "month", "wet"])
    te["pm"] = te["pm"].fillna(te["pc"])
    b = te.assign(bc=(te["pc"] - te["y"]) ** 2, bm=(te["pm"] - te["y"]) ** 2).groupby("station")[["bc", "bm"]].mean()
    return 1 - b["bm"] / b["bc"]


def main() -> int:
    arr, lat, lon, _ = load_year_array(2020)
    land = np.isfinite(arr).mean(axis=0) > 0.9
    st = pd.DataFrame([{"station": s.name, "lat": s.lat, "lon": s.lon, "zone": s.zone}
                       for s in STATIONS if s.name != "Port Blair"]).set_index("station")
    summ = pd.read_csv(EDA / "station_summary.csv", index_col=0)
    ps = pd.read_csv(RES / "per_station_v1.csv")
    ps = ps[(ps["mode"] == "lagged") & (~ps["drop_flagged"])].pivot(index="station", columns="model", values="brier")
    agree = pd.read_csv(EDA / "source_agreement_imdday.csv")
    agree = agree[(agree.season == "year")].pivot(index="station", columns="source", values="hss")
    st["mean_annual_mm"] = summ["mean_annual_mm"]
    st["rainy_share"] = summ["rainy_share"]
    st["bss_markov"] = _markov_bss()
    st["bss_lightgbm"] = 1 - ps["lightgbm"] / ps["climatology"]
    st["hss_era5_vs_imd"] = agree["ERA5"]
    st["hss_power_vs_imd"] = agree["POWER"]
    st.round(4).to_csv(EDA / "india_maps.csv")

    panels = [("mean_annual_mm", "Mean annual rainfall (mm), 1901-2024", "Blues"),
              ("rainy_share", "Share of rainy days (>= 2.5 mm)", "Blues"),
              ("bss_markov", "Brier skill: Markov chain vs climatology", "viridis"),
              ("bss_lightgbm", "Brier skill: LightGBM (first pass) vs climatology", "viridis"),
              ("hss_era5_vs_imd", "Wet-day HSS, ERA5 vs IMD (2001-2020)", "magma"),
              ("hss_power_vs_imd", "Wet-day HSS, POWER vs IMD (2001-2020)", "magma")]
    fig, axes = plt.subplots(2, 3, figsize=(16, 11))
    for ax, (col, title, cmap) in zip(axes.flat, panels, strict=True):
        ax.contour(lon, lat, land.astype(float), levels=[0.5], colors="0.4", linewidths=0.7)
        sc = ax.scatter(st["lon"], st["lat"], c=st[col], cmap=cmap, s=70, edgecolor="k", lw=0.4)
        for name, r in st.iterrows():
            ax.annotate(name[:4], (r["lon"], r["lat"]), fontsize=6, xytext=(3, 3), textcoords="offset points")
        fig.colorbar(sc, ax=ax, shrink=0.75)
        ax.set_title(title, fontsize=10)
        ax.set_aspect("equal")
        ax.set_xlim(67, 98)
        ax.set_ylim(6, 37.5)
    fig.suptitle("Climate, predictability and source agreement at 34 stations")
    fig.tight_layout()
    fig.savefig(EDA / "india_maps.png", dpi=120)
    print(st[["bss_markov", "bss_lightgbm", "hss_era5_vs_imd"]].describe().round(3).to_string())
    print("corr(rainy_share, bss_lightgbm) =", round(st["rainy_share"].corr(st["bss_lightgbm"]), 3))
    print("corr(hss_era5, bss_lightgbm) =", round(st["hss_era5_vs_imd"].corr(st["bss_lightgbm"]), 3))
    return 0


if __name__ == "__main__":
    sys.exit(main())
