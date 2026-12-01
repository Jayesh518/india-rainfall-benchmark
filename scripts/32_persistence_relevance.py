"""Stage 32 (Phase 2): wet/dry persistence and univariate relevance of candidate predictors.

Uses TRAINING years only (rain: 1981-2009; hourly and IMDAA sources: 2001-2009), so nothing here
looks at the validation or test period.
1. Markov structure by zone x season: P(wet | wet yesterday), P(wet | dry yesterday) and the
   persistence gap between them (the signal a rain-history model can exploit).
2. Relevance: ROC AUC of each candidate feature for next-day wet (>= 2.5 mm), computed within each
   station and season (so a feature does not score well merely by separating wet from dry
   stations) and summarised as the median over stations; |AUC - 0.5| is the strength.
Outputs: reports/eda/markov_by_zone_season.csv, feature_relevance.csv, feature_relevance.png
"""

from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from indiarain.config import DATA_INTERIM, DATA_PROCESSED, RAINY_DAY_MM, ROOT, STATIONS

OUT = ROOT / "reports" / "eda"
ZONE = {s.name: s.zone for s in STATIONS}


def season(m: pd.Series) -> pd.Series:
    return pd.Series(np.select([m.isin([6, 7, 8, 9]), m.isin([3, 4, 5]), m.isin([10, 11, 12])],
                               ["JJAS", "MAM", "OND"], "JF"), index=m.index)


def markov() -> pd.DataFrame:
    d = pd.read_parquet(DATA_INTERIM / "d1_station_rain.parquet")
    d["date"] = pd.to_datetime(d["date"])
    d = d[(d.date.dt.year >= 1981) & (d.date.dt.year <= 2009)].sort_values(["station", "date"])
    d["wet"] = d["rain_mm"] >= RAINY_DAY_MM
    d["nxt"] = d.groupby("station")["wet"].shift(-1)
    d = d.dropna(subset=["nxt"])
    d["zone"], d["season"] = d["station"].map(ZONE), season(d["date"].dt.month)
    g = d.groupby(["zone", "season", "wet"])["nxt"].mean().unstack("wet")
    out = pd.DataFrame({"p_wet_given_wet": g[True], "p_wet_given_dry": g[False]})
    out["persistence_gap"] = out["p_wet_given_wet"] - out["p_wet_given_dry"]
    return out.round(3)


def relevance(df: pd.DataFrame, cols: list[str], label: str) -> pd.DataFrame:
    rows = []
    df = df.assign(season=season(df["date"].dt.month).where(lambda s: s == "JJAS", "other"))
    for (st, se), g in df.groupby(["station", "season"]):
        if g["y"].nunique() < 2 or g["y"].mean() < 0.02:
            continue
        for c in cols:
            x = g[c]
            ok = x.notna()
            if ok.sum() < 200 or x[ok].nunique() < 3:
                continue
            rows.append({"feature": c, "season": se, "station": st,
                         "auc": roc_auc_score(g.loc[ok, "y"], x[ok])})
    r = pd.DataFrame(rows)
    s = r.groupby(["feature", "season"])["auc"].median().unstack("season")
    s["strength_JJAS"] = (s["JJAS"] - 0.5).abs()
    s["strength_other"] = (s["other"] - 0.5).abs()
    s["source"] = label
    return s


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    mk = markov()
    mk.to_csv(OUT / "markov_by_zone_season.csv")
    gap = mk.reset_index().pivot(index="zone", columns="season", values="persistence_gap")
    print("persistence gap P(W|W) - P(W|D):")
    print(gap.to_string())

    f = pd.read_parquet(DATA_PROCESSED / "features_lagged.parquet")
    base_cols = [c for c in f.columns if c.startswith(("rain_", "days_since", "wet_", "p_", "omi", "nino", "soi", "dmi"))]
    tr = f[(f.date.dt.year >= 1981) & (f.date.dt.year <= 2009)]
    parts = [relevance(tr, base_cols, "rain history / POWER daily lag1 / indices")]
    h = pd.read_parquet(DATA_PROCESSED / "power_hourly_daily.parquet")
    w = pd.read_parquet(DATA_PROCESSED / "era5_hourly_daily.parquet")
    i = pd.read_parquet(DATA_PROCESSED / "d2_daily.parquet")
    lab = f[["station", "date", "y"]]
    for tab, label in ((h, "POWER hourly aligned"), (w, "ERA5 hourly aligned"), (i, "IMDAA aligned")):
        t = tab.merge(lab, on=["station", "date"])
        t = t[(t.date.dt.year >= 2001) & (t.date.dt.year <= 2009)]
        parts.append(relevance(t, [c for c in tab.columns if c not in ("station", "date")], label))
    rel = pd.concat(parts).sort_values("strength_JJAS", ascending=False)
    rel.round(4).to_csv(OUT / "feature_relevance.csv")
    print("\nTop 20 by strength in JJAS:\n", rel.head(20)[["JJAS", "other", "source"]].round(3).to_string())
    print("\nBest per source (JJAS):\n", rel.groupby("source")["strength_JJAS"].max().round(3).to_string())

    top = rel.head(30).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 10))
    colors = dict(zip(rel["source"].unique(), plt.cm.tab10.colors, strict=False))
    ax.barh(top.index, top["JJAS"] - 0.5, color=[colors[s] for s in top["source"]])
    for k, c in colors.items():
        ax.barh([], [], color=c, label=k)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("median within-station AUC - 0.5 (JJAS, training years)")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("Univariate relevance for next-day rain, top 30")
    fig.tight_layout()
    fig.savefig(OUT / "feature_relevance.png", dpi=120)
    return 0


if __name__ == "__main__":
    sys.exit(main())
