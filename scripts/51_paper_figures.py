"""Stage 51 (Phase 15): paper figures from the frozen test-year results.

Outputs (reports/figures): model_brier.png, source_ablation.png, skill_map.png, shap_families.png.
"""

from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from indiarain.config import ROOT, STATIONS

RES = ROOT / "reports" / "results"
FIG = ROOT / "reports" / "figures"
BLUE, GREY, ORANGE = "#2b6cb0", "#8a8f98", "#d9822b"


def model_brier() -> None:
    m = pd.read_csv(ROOT / "results" / "metrics.csv").sort_values("brier")
    m = m[~m["model"].isin(["persistence"])].head(22).iloc[::-1]
    clim = pd.read_csv(RES / "test_main.csv").query("model == 'climatology_doy'")["brier"].iloc[0]
    colour = [BLUE if "ERA5" in str(s) else GREY for s in m["predictor_source"]]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(m["model"], m["brier"], color=colour)
    ax.axvline(clim, color=ORANGE, ls="--", lw=1.2)
    ax.text(clim, -0.9, " climatology", color=ORANGE, fontsize=8, va="top")
    ax.set_xlim(0.09, 0.125)
    ax.set_xlabel("Brier score, test 2015-2024 (lower is better)")
    ax.set_title("Calibrated forecasts: tabular models (blue), sequence/graph and baselines (grey)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "model_brier.png", dpi=150)


def source_ablation() -> None:
    a = pd.read_csv(RES / "test_ablation.csv")
    a = a[a["period"] == "2015-2024"]
    a = a[a["arm"] != "R"]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    y = np.arange(len(a))
    late = a["arm"].str.endswith("_late")
    ax.barh(y, a["gain_over_R"], xerr=[a["gain_over_R"] - a["gain_lo"], a["gain_hi"] - a["gain_over_R"]],
            color=np.where(late, GREY, BLUE), capsize=2)
    ax.set_yticks(y, a["arm"])
    ax.invert_yaxis()
    ax.set_xlabel("Brier gain over rain history alone (higher is better), 95% block bootstrap")
    ax.set_title("Predictor sources: strict 21 UTC cut-off (blue) vs late windows (grey)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "source_ablation.png", dpi=150)


def skill_map() -> None:
    s = pd.read_csv(RES / "test_by_station.csv").query("model == 'lightgbm_cal'")
    meta = pd.DataFrame([{"station": x.name, "lat": x.lat, "lon": x.lon} for x in STATIONS])
    s = s.merge(meta, on="station")
    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    sc = ax.scatter(s["lon"], s["lat"], c=s["bss"], s=120, cmap="viridis", edgecolor="k", linewidth=0.4)
    for _, r in s.iterrows():
        ax.annotate(r["station"], (r["lon"], r["lat"]), fontsize=6, xytext=(3, 3), textcoords="offset points")
    fig.colorbar(sc, label="Brier skill vs climatology, LightGBM, test 2015-2024")
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.set_aspect(1.1)
    fig.tight_layout()
    fig.savefig(FIG / "skill_map.png", dpi=150)


def shap_families() -> None:
    f = pd.read_csv(RES / "shap_families.csv", index_col=0)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    f["mean_abs_shap_lightgbm"].sort_values().plot.barh(ax=axes[0], color=BLUE)
    axes[0].set_xlabel("sum of mean |SHAP| (LightGBM)")
    f["permutation_brier_increase"].sort_values().plot.barh(ax=axes[1], color=ORANGE)
    axes[1].set_xlabel("Brier increase when the family is shuffled")
    axes[1].set_ylabel("")
    fig.tight_layout()
    fig.savefig(FIG / "shap_families.png", dpi=150)


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    for fn in (model_brier, source_ablation, skill_map, shap_families):
        fn()
        print("done", fn.__name__, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
