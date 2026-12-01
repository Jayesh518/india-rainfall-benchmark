"""Stage 29 (Phase 2): how well do IMDAA, POWER and ERA5 agree with IMD rainfall, on the IMD day?

Each source is summed over exactly the IMD rainfall day d (03 UTC d-1 to 03 UTC d = 08:30 IST),
respecting each stamp convention:
  POWER hourly  stamps are hour-beginning  -> stamps 03Z(d-1) .. 02Z(d)
  ERA5 hourly   precipitation is preceding hour -> stamps 04Z(d-1) .. 03Z(d)
  IMDAA 6-hourly APCP (best-correlating window, stage 16) -> stamps 06/12/18Z(d-1), 00Z(d)
This is a measurement comparison, not a forecast feature, so the full window is used (the
leak-safe feature windows of stages 17/20/24 end earlier). Common period 2001-2020, 34 stations.

Per station x source: Pearson and Spearman r, total ratio (source/IMD), wet-day frequency bias,
POD/FAR/HSS for rain >= 2.5 mm, POD/FAR for heavy rain >= 64.5 mm, all for the year and JJAS.
Outputs: reports/eda/source_agreement_imdday.csv, source_agreement_zone.csv,
         source_agreement_imdday.png, temperature_agreement.csv
"""

from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from indiarain.config import DATA_INTERIM, DATA_RAW, HEAVY_RAIN_MM, RAINY_DAY_MM, ROOT, STATIONS

OUT = ROOT / "reports" / "eda"
ZONE = {s.name: s.zone for s in STATIONS}


def _hourly(folder: str, rain: str, temp: str, first_hour: int) -> pd.DataFrame:
    frames = []
    for f in sorted((DATA_RAW / folder).glob("*.parquet")):
        d = pd.read_parquet(f, columns=[rain, temp]).reset_index()
        d["station"] = f.stem.rsplit("_", 1)[0].replace("_", " ")
        frames.append(d)
    h = pd.concat(frames, ignore_index=True)
    shifted = h["time"] - pd.Timedelta(hours=first_hour)
    h["date"] = shifted.dt.floor("D") + pd.Timedelta(days=1)
    g = h.groupby(["station", "date"])
    out = pd.DataFrame({"rain": g[rain].sum(), "t2m": g[temp].mean(), "n": g[rain].count()})
    return out[out["n"] == 24].drop(columns="n")


def _imdaa() -> pd.DataFrame:
    d = pd.read_parquet(DATA_INTERIM / "d2_station_6h.parquet", columns=["time", "station", "APCP", "T2M"])
    shifted = d["time"] - pd.Timedelta(hours=3, seconds=1)
    d["date"] = shifted.dt.floor("D") + pd.Timedelta(days=1)
    g = d.groupby(["station", "date"])
    out = pd.DataFrame({"rain": g["APCP"].sum(), "t2m": g["T2M"].mean() - 273.15, "n": g["APCP"].count()})
    return out[out["n"] == 4].drop(columns="n")


def scores(obs: np.ndarray, est: np.ndarray) -> dict[str, float]:
    o, e = obs >= RAINY_DAY_MM, est >= RAINY_DAY_MM
    a, b, c, d = (o & e).sum(), (~o & e).sum(), (o & ~e).sum(), (~o & ~e).sum()
    n = a + b + c + d
    exp = ((a + b) * (a + c) + (c + d) * (b + d)) / n
    oh, eh = obs >= HEAVY_RAIN_MM, est >= HEAVY_RAIN_MM
    return {
        "pearson": np.corrcoef(obs, est)[0, 1],
        "spearman": pd.Series(obs).rank().corr(pd.Series(est).rank()),
        "total_ratio": est.sum() / obs.sum() if obs.sum() else np.nan,
        "wet_freq_bias": (a + b) / (a + c) if (a + c) else np.nan,
        "pod": a / (a + c) if (a + c) else np.nan,
        "far": b / (a + b) if (a + b) else np.nan,
        "hss": (a + d - exp) / (n - exp) if n != exp else np.nan,
        "heavy_obs": int(oh.sum()),
        "heavy_pod": (oh & eh).sum() / oh.sum() if oh.sum() else np.nan,
        "heavy_far": (~oh & eh).sum() / eh.sum() if eh.sum() else np.nan,
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    d1 = pd.read_parquet(DATA_INTERIM / "d1_station_rain.parquet")
    d1["date"] = pd.to_datetime(d1["date"])
    d1 = d1.set_index(["station", "date"])[["rain_mm"]]
    d1.columns = pd.MultiIndex.from_tuples([("IMD", "rain")])
    sources = {
        "IMDAA": _imdaa(),
        "POWER": _hourly("d3_power_hourly", "PRECTOTCORR", "T2M", 3),
        "ERA5": _hourly("d4_era5_hourly", "precipitation", "temperature_2m", 4),
    }
    joined = pd.concat(sources, axis=1).join(d1, how="inner")
    yr = joined.index.get_level_values("date").year
    joined = joined[(yr >= 2001) & (yr <= 2020)].dropna()
    month = joined.index.get_level_values("date").month
    rows = []
    for season, mask in (("year", np.ones(len(joined), bool)), ("JJAS", (month >= 6) & (month <= 9))):
        sub = joined[mask]
        for st, g in sub.groupby(level="station"):
            for src in sources:
                rows.append({"station": st, "zone": ZONE[st], "season": season, "source": src,
                             "days": len(g), **scores(g[("IMD", "rain")].to_numpy(), g[(src, "rain")].to_numpy())})
    res = pd.DataFrame(rows)
    res.round(4).to_csv(OUT / "source_agreement_imdday.csv", index=False)

    num = ["pearson", "spearman", "total_ratio", "wet_freq_bias", "pod", "far", "hss", "heavy_pod", "heavy_far"]
    zone = res.groupby(["season", "zone", "source"])[num].median().round(3)
    zone.to_csv(OUT / "source_agreement_zone.csv")
    overall = res.groupby(["season", "source"])[num].median().round(3)
    print(overall.to_string())
    best = res[res.season == "year"].loc[lambda d: d.groupby("station")["hss"].idxmax()]
    print("\nbest source by wet-day HSS (stations):", best["source"].value_counts().to_dict())
    best.groupby("source")["station"].apply(list).to_csv(OUT / "source_best_by_station.csv")

    pair = {}
    for a, b in (("IMDAA", "POWER"), ("IMDAA", "ERA5"), ("POWER", "ERA5")):
        pair[f"{a}-{b} rain r"] = joined.groupby(level="station").apply(
            lambda g, a=a, b=b: np.corrcoef(g[(a, "rain")], g[(b, "rain")])[0, 1]).median()
        diff = joined[(a, "t2m")] - joined[(b, "t2m")]
        pair[f"{a}-{b} T2m bias degC"] = diff.groupby(level="station").mean().median()
        pair[f"{a}-{b} T2m r"] = joined.groupby(level="station").apply(
            lambda g, a=a, b=b: np.corrcoef(g[(a, "t2m")], g[(b, "t2m")])[0, 1]).median()
    pd.Series(pair).round(3).to_csv(OUT / "temperature_agreement.csv", header=["median_over_stations"])
    print("\ninter-source:", {k: round(v, 3) for k, v in pair.items()})

    fig, axes = plt.subplots(1, 3, figsize=(15, 8), sharey=True)
    yr_ = res[res.season == "year"].pivot(index="station", columns="source", values=["pearson", "hss", "total_ratio"])
    order = yr_[("hss", "ERA5")].sort_values().index
    for ax, metric in zip(axes, ["pearson", "hss", "total_ratio"], strict=True):
        for src, mk in zip(sources, "osd", strict=True):
            ax.scatter(yr_.loc[order, (metric, src)], range(len(order)), marker=mk, label=src, s=28)
        ax.set_title(metric)
        ax.grid(alpha=0.3)
    axes[2].axvline(1, color="k", lw=0.8)
    axes[0].set_yticks(range(len(order)), order, fontsize=8)
    axes[0].legend()
    fig.suptitle("Agreement with IMD rainfall on the IMD day, 2001-2020")
    fig.tight_layout()
    fig.savefig(OUT / "source_agreement_imdday.png", dpi=130)
    return 0


if __name__ == "__main__":
    sys.exit(main())
