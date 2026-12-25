"""Build every figure and table of the paper from the result files (nothing typed by hand).
Run from the repo root: python paper/make_assets.py"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from indiarain.config import ROOT, STATIONS

RES, FIG, TAB = ROOT / "reports" / "results", ROOT / "paper" / "figures", ROOT / "paper" / "tables"
COL, WIDE = 3.45, 7.1
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 8,
                     "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42})
FAMILY = {"ensemble": ("Ensemble", "#6a54d9"), "boosting": ("Boosting", "#0b8f7d"), "forest": ("Trees/forests", "#4d8a16"), "linear": ("Linear", "#1b66c9"),
          "probabilistic": ("Probabilistic", "#8c7400"), "kernel": ("SVM", "#c2552a"), "instance": ("k-NN", "#7a5fae"), "glassbox": ("Glass-box", "#0b7fb0"),
          "neural": ("MLP", "#bd2f8c"), "deep": ("Sequence/graph", "#b86b00"), "baseline": ("Baseline", "#66708a")}


def csv(name: str) -> pd.DataFrame:
    return pd.read_csv(RES / f"{name}.csv")


def site(name: str):
    return json.loads((ROOT / "site" / "data" / f"{name}.json").read_text(encoding="utf-8"))


def save(fig, name: str) -> None:
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def table(name: str, head: list[str], rows: list[list[str]], spec: str) -> None:
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    (TAB / f"{name}.tex").write_text(f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{' & '.join(head)} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n", encoding="utf-8")


def pipeline() -> None:
    fig, ax = plt.subplots(figsize=(WIDE, 1.55))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 22)
    ax.axis("off")
    boxes = [("Sources\nIMD, ERA5,\nPOWER,\nIMDAA", "#dbe8fb"), ("Cut-off\ninputs end\n21:00 UTC\non day $t-1$", "#fde7c2"),
             ("Features\nrain history,\nwindows, season,\nneighbours", "#d8f0ea"), ("Models\nfit and tuned on\n2001-2014 only", "#e8e2fb"),
             ("Calibration\nisotonic on\nout-of-fold rows", "#fbe0ee"), ("Test\n2015-2024,\nscored once", "#e4e7ee")]
    for i, (text, colour) in enumerate(boxes):
        x = i * 17
        ax.add_patch(FancyBboxPatch((x + 0.5, 4), 13.5, 14, boxstyle="round,pad=0.4", fc=colour, ec="#33415e", lw=0.7))
        ax.text(x + 7.25, 11, text, ha="center", va="center", fontsize=6.6, linespacing=1.35)
        if i:
            ax.add_patch(FancyArrowPatch((x - 2.6, 11), (x + 0.1, 11), arrowstyle="-|>", mutation_scale=7, color="#33415e", lw=0.8))
    save(fig, "pipeline")


def data_figures(labels: pd.DataFrame) -> None:
    meta = {s.name: s for s in STATIONS}
    rate = labels.groupby("station")["y"].mean()
    fig, ax = plt.subplots(figsize=(COL, 3.3))
    sc = ax.scatter([meta[s].lon for s in rate.index], [meta[s].lat for s in rate.index], c=rate.to_numpy() * 100, s=34, cmap="YlGnBu", ec="black", lw=0.4)
    for s in rate.index:
        ax.annotate(s[:5], (meta[s].lon, meta[s].lat), fontsize=4.6, xytext=(3, 1), textcoords="offset points")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_aspect(1.08)
    fig.colorbar(sc, ax=ax, shrink=0.8, label="Rainy days (%)")
    save(fig, "cities")

    zones = pd.Series([meta[s].zone.replace("_", " ") for s in rate.index]).value_counts()
    wet = labels["y"].mean()
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDE, 2.2), gridspec_kw={"width_ratios": [1.6, 1]})
    wedges, _ = a.pie(zones, colors=plt.cm.tab20(np.linspace(0, 1, len(zones))), startangle=90, wedgeprops={"ec": "white", "lw": 0.6})
    a.legend(wedges, [f"{z} ({n})" for z, n in zones.items()], fontsize=6.5, frameon=False, loc="center left", bbox_to_anchor=(0.98, 0.5))
    a.set_title("(a) Cities per climate zone")
    b.pie([1 - wet, wet], labels=["dry", "rainy"], autopct="%.1f%%", colors=["#d9dee9", "#1b66c9"], startangle=90, wedgeprops={"width": 0.45, "ec": "white"}, pctdistance=0.77)
    b.set_title("(b) Station-days, 2001-2024")
    save(fig, "composition")

    m = labels.assign(month=labels["date"].dt.month).groupby("month")["y"].mean() * 100
    fig, ax = plt.subplots(figsize=(COL, 1.8))
    ax.bar(m.index, m, color=["#b86b00" if 6 <= i <= 9 else "#1b66c9" for i in m.index])
    ax.set_xticks(range(1, 13), list("JFMAMJJASOND"))
    ax.set_ylabel("Rainy days (%)")
    ax.set_xlabel("Month (orange: June-September monsoon)")
    save(fig, "monthly")


def results() -> list[dict]:
    models = site("models")["models"]
    shown = [m for m in models if m["key"] != "persistence"]
    fig, ax = plt.subplots(figsize=(COL, 4.6))
    y = np.arange(len(shown))[::-1]
    for yy, m in zip(y, shown, strict=True):
        ax.barh(yy, m["bss"], color=FAMILY[m["family"]][1], height=0.75)
        ax.plot([m["bss_lo"], m["bss_hi"]], [yy, yy], color="black", lw=0.7)
    ax.set_yticks(y, [m["name"] for m in shown], fontsize=6)
    ax.set_xlabel("Brier skill score (bar) with 95% interval (line)")
    used = list(dict.fromkeys(m["family"] for m in shown))
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=FAMILY[f][1]) for f in used], labels=[FAMILY[f][0] for f in used], fontsize=5.5, loc="lower right", frameon=False)
    save(fig, "skill")

    fam = pd.Series([FAMILY[m["family"]][0] for m in models]).value_counts()
    colours = {v[0]: v[1] for v in FAMILY.values()}
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    ax.pie(fam, labels=[f"{k} ({v})" for k, v in fam.items()], colors=[colours[k] for k in fam.index], textprops={"fontsize": 6}, wedgeprops={"width": 0.45, "ec": "white"})
    save(fig, "families")

    rows = []
    for i, m in enumerate(models, 1):
        mark = r"$^{\dagger}$" if m["key"] == "adaboost" else ""
        rows.append([str(i), m["name"] + mark, FAMILY[m["family"]][0], f"{m['brier']:.4f}", f"{m['bss']:.3f}", f"[{m['bss_lo']:.3f}, {m['bss_hi']:.3f}]",
                     f"{m['auc']:.3f}", f"{m['ece']:.4f}", f"{m['hss']:.3f}", f"{m['pod']:.3f}", f"{m['far']:.3f}"])
    table("main", ["Rank", "Method", "Family", "Brier", "BSS", "95\\% interval", "AUC", "ECE", "HSS", "POD", "FAR"], rows, "rllcccccccc")

    ranks = csv("test_ranking").sort_values("mean_rank")
    names = {m["key"]: m["name"] for m in models}
    cd = float(ranks["critical_difference_05"].iloc[0])
    fig, ax = plt.subplots(figsize=(COL, 3.4))
    y = np.arange(len(ranks))[::-1]
    ax.hlines(y, 1, ranks["mean_rank"], color="#c8d0e0", lw=0.8)
    ax.scatter(ranks["mean_rank"], y, s=14, color="#1b66c9")
    ax.set_yticks(y, [names.get(k.replace("_cal", ""), k.replace("_cal", "")) for k in ranks["model"]], fontsize=6)
    best = ranks["mean_rank"].iloc[0]
    ax.axvspan(best, best + cd, color="#0b8f7d", alpha=0.13)
    ax.set_xlabel(f"Mean rank over 34 cities (shaded: within CD = {cd:.2f} of best)")
    save(fig, "ranks")

    paired = csv("test_paired")
    nice = lambda k: names.get(k.replace("_cal", ""), k)  # noqa: E731
    table("paired", ["A", "B", "Brier gain of A", "95\\% interval"],
          [[nice(r.a), nice(r.b), f"{r.brier_gain_a_over_b:.5f}", f"[{r.lo:.5f}, {r.hi:.5f}]"] for r in paired.itertuples()], "llcc")
    return models


def breakdowns() -> None:
    zone = csv("test_by_zone")
    keep = [("stack_cal", "Stack"), ("lightgbm_cal", "LightGBM"), ("catboost_cal", "CatBoost"), ("mlp_cal", "MLP"), ("ebm_cal", "EBM"), ("rf_cal", "Random forest"),
            ("logistic_l2_cal", "Logistic"), ("knn_cal", "k-NN"), ("markov1", "Markov chain")]
    piv = zone.pivot_table(index="zone", columns="model", values="bss")[[k for k, _ in keep]]
    piv = piv.sort_values("stack_cal", ascending=False)
    fig, ax = plt.subplots(figsize=(WIDE, 2.9))
    im = ax.imshow(piv.to_numpy(), cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(keep)), [v for _, v in keep])
    ax.set_yticks(range(len(piv)), [z.replace("_", " ") for z in piv.index])
    mid = np.nanmean([np.nanmin(piv.to_numpy()), np.nanmax(piv.to_numpy())])
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.5, color="black" if v > mid else "white")
    fig.colorbar(im, ax=ax, label="Brier skill score", shrink=0.9)
    save(fig, "zones")

    st = sorted(site("stations"), key=lambda s: -s["bss_lightgbm"])
    fig, ax = plt.subplots(figsize=(WIDE, 2.2))
    x = np.arange(len(st))
    ax.bar(x - 0.2, [s["bss_lightgbm"] for s in st], 0.4, label="LightGBM", color="#0b8f7d")
    ax.bar(x + 0.2, [s["bss_logistic"] for s in st], 0.4, label="Logistic", color="#1b66c9")
    ax.set_xticks(x, [s["name"] for s in st], rotation=65, ha="right", fontsize=5.5)
    ax.set_ylabel("Brier skill score")
    ax.legend(frameon=False)
    save(fig, "stations")

    strata = csv("test_strata")
    order = [("stack_cal", "Stack"), ("lightgbm_cal", "LightGBM"), ("logistic_l2_cal", "Logistic"), ("markov1", "Markov chain"), ("climatology_doy", "Climatology"), ("persistence", "Persistence")]
    get = lambda s, m, c: strata[(strata.stratum == s) & (strata.model == m)][c].iloc[0]  # noqa: E731
    table("strata", ["Method", "All", "JJAS", "Other", "Heavy detected"],
          [[n, f"{get('all', k, 'brier'):.4f}", f"{get('JJAS', k, 'brier'):.4f}", f"{get('other_months', k, 'brier'):.4f}",
            f"{get('heavy_next_day_ge64.5', k, 'detected_at_threshold'):.3f}"] for k, n in order], "lcccc")


def ablation() -> None:
    ab = csv("test_ablation")
    main = ab[ab.period == "2015-2024"].set_index("arm")
    arms = [("R+ERA5", "ERA5"), ("R+POWER", "POWER"), ("R+ERA5+POWER", "ERA5+POWER")]
    fig, ax = plt.subplots(figsize=(COL, 2.0))
    x = np.arange(len(arms))
    for off, suffix, colour, label in [(-0.2, "", "#0b8f7d", "strict (21 UTC)"), (0.2, "_late", "#c2552a", "late (02 UTC, leaks)")]:
        v = np.array([main.loc[a + suffix, "gain_over_R"] for a, _ in arms])
        err = np.array([[v[i] - main.loc[a + suffix, "gain_lo"], main.loc[a + suffix, "gain_hi"] - v[i]] for i, (a, _) in enumerate(arms)]).T
        ax.bar(x + off, v, 0.4, yerr=err, capsize=2, color=colour, label=label, error_kw={"lw": 0.7})
    ax.set_xticks(x, [n for _, n in arms])
    ax.set_ylabel("Brier gain over rain history")
    ax.legend(frameon=False)
    save(fig, "ablation")


def calibration() -> None:
    rc = csv("reliability_curves")
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.9), sharey=True)
    for ax, (key, title) in zip(axes, [("lightgbm", "LightGBM"), ("logistic_l2", "Logistic")], strict=True):
        ax.plot([0, 1], [0, 1], "--", color="grey", lw=0.7)
        for cal, colour, label in [("none", "#c2552a", "raw"), ("isotonic", "#1b66c9", "isotonic")]:
            d = rc[(rc.model == key) & (rc.calibration == cal)]
            ax.plot(d.mean_pred, d.obs_freq, "o-", ms=2.5, lw=0.9, color=colour, label=label)
        ax.set_title(title)
        ax.set_xlabel("Forecast probability")
    axes[0].set_ylabel("Observed frequency")
    axes[0].legend(frameon=False)
    save(fig, "reliability")
    c = csv("conformal_coverage")
    table("conformal", ["Target", "All", "Rainy", "Dry", "JJAS", "Empty sets"],
          [[f"{r.target_coverage:.2f}", f"{r.coverage:.3f}", f"{r.coverage_wet_days:.3f}", f"{r.coverage_dry_days:.3f}", f"{r.coverage_JJAS:.3f}", f"{r.empty:.3f}"] for r in c.itertuples()], "cccccc")


def explanation() -> None:
    s = csv("shap_families")
    names = [n.replace(" windows", "").replace("calendar and station", "calendar/station") for n in s.family]
    colours = ["#0b8f7d", "#1b66c9", "#b86b00", "#bd2f8c", "#6a54d9"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL, 1.9), gridspec_kw={"width_ratios": [1, 1.1]})
    a.pie(s.mean_abs_shap_lightgbm, colors=colours, autopct="%.0f%%", pctdistance=0.75, textprops={"fontsize": 5.5, "color": "white"}, wedgeprops={"width": 0.5, "ec": "white"})
    a.set_title("(a) Share of mean |SHAP|")
    a.legend(names, fontsize=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.06), ncol=2)
    b.barh(range(len(s)), s.permutation_brier_increase, color=colours)
    b.set_yticks(range(len(s)), names, fontsize=5.5)
    b.invert_yaxis()
    b.set_title("(b) Permutation: Brier rise")
    fig.tight_layout()
    save(fig, "attribution")


def decisions_and_probes() -> None:
    r = csv("reservoir_value").set_index("forecast")
    order = [("none", "No forecast"), ("climatology", "Climatology"), ("logistic_l2", "Logistic"), ("graph", "Graph"), ("lightgbm", "LightGBM"), ("oracle", "Perfect")]
    fig, ax = plt.subplots(figsize=(COL, 1.8))
    v = [r.loc[k, "mean"] for k, _ in order]
    ax.bar(range(len(order)), v, color=["#66708a"] * 2 + ["#1b66c9", "#b86b00", "#0b8f7d", "#c8d0e0"])
    ax.set_ylim(min(v) - 0.003, max(v) + 0.001)
    ax.set_xticks(range(len(order)), [n for _, n in order], rotation=30, ha="right")
    ax.set_ylabel("Mean reward per day")
    save(fig, "reservoir")

    f = csv("foundation_test")
    label = {"base": "Base features", "rawgrid": "+ PCA of ERA5 grid", "climax_india": "+ ClimaX (India)", "climax_global": "+ ClimaX (global)", "climax_both": "+ ClimaX (both)"}
    table("foundation", ["Arm", "Brier", "Gain over base", "95\\% interval"],
          [[label[r.arm], f"{r.brier:.5f}", "--" if r.arm == "base" else f"{r.gain_over_base:.5f}", "--" if r.arm == "base" else f"[{r.lo:.5f}, {r.hi:.5f}]"] for r in f.itertuples()], "lccc")


def live() -> None:
    d = csv("live_scores")
    order = [("climatology", "Climatology"), ("wet_markov", "Markov chain"), ("logistic_l2", "Logistic"), ("mlp", "MLP"), ("rf", "Random forest"), ("hist_gb", "HistGB"),
             ("catboost", "CatBoost"), ("xgboost", "XGBoost"), ("lightgbm", "LightGBM"), ("vote_gbm", "GBM vote"), ("stack", "Stack"), ("gru", "GRU"), ("transformer", "Transformer"),
             ("extra_trees", "Extra trees"), ("ebm", "EBM"), ("svm_rbf", "SVM (RBF)"), ("elasticnet", "Elastic net"), ("adaboost", "AdaBoost"), ("lda", "LDA"), ("knn", "k-NN")]
    piv = d.pivot_table(index="model", columns="h", values="brier")
    table("live", ["Method", "$h{=}1$", "$h{=}2$", "$h{=}3$", "$h{=}4$", "$h{=}5$"], [[n] + [f"{piv.loc[k, h]:.4f}" if piv.loc[k, h] == piv.loc[k, h] else "--" for h in range(1, 6)] for k, n in order], "lccccc")
    fig, ax = plt.subplots(figsize=(COL, 2.0))
    for k, n, c in [("stack", "Stack", "#6a54d9"), ("lightgbm", "LightGBM", "#0b8f7d"), ("logistic_l2", "Logistic", "#1b66c9"), ("gru", "GRU", "#b86b00")]:
        s = d[d.model == k].sort_values("h")
        ax.plot(s.h, s.bss, "o-", ms=3, lw=1, label=n, color=c)
    ax.set_xticks(range(1, 6))
    ax.set_xlabel("Forecast day $h$")
    ax.set_ylabel("Brier skill score")
    ax.legend(frameon=False)
    save(fig, "live")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    labels = pd.read_parquet(ROOT / "data" / "processed" / "features_v2.parquet", columns=["station", "date", "y"])
    pipeline()
    data_figures(labels)
    results()
    breakdowns()
    ablation()
    calibration()
    explanation()
    decisions_and_probes()
    live()
    print("figures:", len(list(FIG.glob("*.pdf"))), "tables:", len(list(TAB.glob("*.tex"))))


if __name__ == "__main__":
    main()
