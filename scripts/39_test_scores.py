"""Stage 39 (Phases 4-6): score the frozen test predictions. Safe to re-run; it never refits.

Main table (every model, raw and calibrated), paired block-bootstrap gains, strata (season, zone,
station, heavy-rain days), the unstable-label sensitivity, Friedman/Nemenyi ranking over stations,
McNemar tests, and the predictor-source ablation. Outputs (reports/results): test_main.csv,
test_paired.csv, test_by_station.csv, test_by_zone.csv, test_strata.csv, test_ranking.csv,
test_ablation.csv, test_mcnemar.csv and reports/figures/critical_difference.png
"""

from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, studentized_range

from indiarain.config import HEAVY_RAIN_MM, ROOT, STATIONS
from indiarain.evaluation import cv

OUT = ROOT / "reports" / "results"
FIG = ROOT / "reports" / "figures"
ZONE = {s.name: s.zone for s in STATIONS}
FLAGGED = ["Pune", "Shillong", "Coimbatore", "Leh"]
BASELINES = ["always_dry", "persistence", "climatology_doy", "markov1", "markov2",
             "logistic_history", "hmm3", "sarimax"]


def thresholds(cfg: dict, base_oof: pd.DataFrame) -> dict[str, float]:
    thr = {k: v for k, v in cfg["thresholds"].items() if not k.startswith("arm:")}
    thr = {**{k + "_cal": v for k, v in thr.items()}, **thr}
    for b in BASELINES:
        if b in base_oof:
            ok = base_oof[b].notna()
            thr[b] = cv.best_hss_threshold(base_oof.loc[ok, "y"].to_numpy(), base_oof.loc[ok, b].to_numpy())
    return thr


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((OUT / "frozen_config.json").read_text())
    t = pd.read_parquet(OUT / "test_preds.parquet")
    arms = pd.read_parquet(OUT / "test_preds_arms.parquet")
    base_oof = pd.read_parquet(OUT / "baselines_oof.parquet")
    thr = thresholds(cfg, base_oof)
    y, ref = t["y"].to_numpy(), t["climatology"].to_numpy()
    blocks = cv.block_ids(t["date"])
    ref_loss = (ref - y) ** 2
    models = [c for c in t.columns if c not in ("station", "date", "y", "y_mm", "climatology")]

    rows = []
    for m in models:
        p = np.clip(t[m].to_numpy(), cv.EPS, 1 - cv.EPS)
        s = cv.score(y, p, ref, thr.get(m))
        _, lo, hi = cv.block_bootstrap(blocks, (p - y) ** 2, ref_loss)
        rows.append({"model": m, "calibrated": m.endswith("_cal"), "brier": s["brier"],
                     "bss_vs_clim": s["bss"], "gain_lo": lo, "gain_hi": hi, "logloss": s["logloss"],
                     "auc": s["auc"], "ece": s["ece"], "hss": s["hss"], "csi": s["csi"],
                     "ets": s["ets"], "pod": s["pod"], "far": s["far"], "threshold": s["threshold"]})
    main_tab = pd.DataFrame(rows).sort_values("brier")
    main_tab.round(5).to_csv(OUT / "test_main.csv", index=False)
    print(main_tab.round(4).to_string(index=False))

    # paired comparisons among calibrated models and baselines
    cal = [m for m in models if m.endswith("_cal")]
    best = main_tab[main_tab["calibrated"]].iloc[0]["model"]
    pairs = [(best, "logistic_l2_cal"), (best, "markov1"), (best, "climatology_doy"), (best, "persistence"),
             ("markov1", "climatology_doy"), ("lightgbm_cal", "logistic_l2_cal"), ("lightgbm_cal", "xgboost_cal"),
             ("catboost_cal", "lightgbm_cal"), ("stack_cal", "vote_gbm_cal")]
    pr = []
    for a, b in pairs:
        if a in t and b in t:
            la, lb = (np.clip(t[a], cv.EPS, 1 - cv.EPS) - y) ** 2, (np.clip(t[b], cv.EPS, 1 - cv.EPS) - y) ** 2
            g, lo, hi = cv.block_bootstrap(blocks, la.to_numpy(), lb.to_numpy())
            pr.append({"a": a, "b": b, "brier_gain_a_over_b": g, "lo": lo, "hi": hi,
                       "a_beats_b": lo > 0, "b_beats_a": hi < 0})
    pd.DataFrame(pr).round(5).to_csv(OUT / "test_paired.csv", index=False)
    print(pd.DataFrame(pr).round(5).to_string(index=False))

    # strata for a handful of headline models
    head = [m for m in (best, "lightgbm_cal", "logistic_l2_cal", "markov1", "climatology_doy", "persistence") if m in t]
    month = t["date"].dt.month
    strata = {"all": np.ones(len(t), bool), "JJAS": month.isin([6, 7, 8, 9]).to_numpy(),
              "other_months": ~month.isin([6, 7, 8, 9]).to_numpy(),
              "without_flagged_stations": ~t["station"].isin(FLAGGED).to_numpy(),
              "heavy_next_day_ge64.5": (t["y_mm"] >= HEAVY_RAIN_MM).to_numpy()}
    srows = []
    for sname, mask in strata.items():
        for m in head:
            p = np.clip(t.loc[mask, m].to_numpy(), cv.EPS, 1 - cv.EPS)
            if sname.startswith("heavy"):
                srows.append({"stratum": sname, "model": m, "n": int(mask.sum()), "mean_prob": p.mean(),
                              "detected_at_threshold": float((p >= thr.get(m, 0.5)).mean())})
            else:
                s = cv.score(y[mask], p, ref[mask], thr.get(m))
                srows.append({"stratum": sname, "model": m, "n": int(mask.sum()), "brier": s["brier"],
                              "bss_vs_clim": s["bss"], "hss": s["hss"], "auc": s["auc"]})
    pd.DataFrame(srows).round(4).to_csv(OUT / "test_strata.csv", index=False)

    # per station and per zone, calibrated models only
    bs = []
    for st, g in t.groupby("station"):
        for m in [*cal, "markov1", "persistence", "climatology_doy"]:
            if m in t:
                p = np.clip(g[m].to_numpy(), cv.EPS, 1 - cv.EPS)
                bs.append({"station": st, "zone": ZONE[st], "model": m, "brier": float(np.mean((p - g["y"]) ** 2)),
                           "brier_clim": float(np.mean((g["climatology"] - g["y"]) ** 2)), "n": len(g)})
    bst = pd.DataFrame(bs)
    bst["bss"] = 1 - bst["brier"] / bst["brier_clim"]
    bst.round(5).to_csv(OUT / "test_by_station.csv", index=False)
    zt = bst.groupby(["zone", "model"]).apply(
        lambda d: 1 - np.average(d["brier"], weights=d["n"]) / np.average(d["brier_clim"], weights=d["n"]),
        include_groups=False).rename("bss").reset_index()
    zt.round(4).to_csv(OUT / "test_by_zone.csv", index=False)

    # Friedman test over stations, Nemenyi critical difference
    pivot = bst[bst["model"].isin([*cal, "markov1", "persistence", "climatology_doy"])].pivot(
        index="station", columns="model", values="brier")
    stat, pval = friedmanchisquare(*[pivot[c] for c in pivot.columns])
    ranks = pivot.rank(axis=1).mean().sort_values()
    k, n = pivot.shape[1], pivot.shape[0]
    q = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6 * n))
    pd.DataFrame({"model": ranks.index, "mean_rank": ranks.to_numpy(), "critical_difference_05": cd}).round(3).to_csv(
        OUT / "test_ranking.csv", index=False)
    print(f"Friedman chi2={stat:.1f} p={pval:.2e}; Nemenyi CD={cd:.2f} over {n} stations, {k} models")
    fig, ax = plt.subplots(figsize=(9, 0.32 * k + 1.5))
    ax.barh(ranks.index[::-1], ranks.to_numpy()[::-1], color="tab:blue")
    ax.axvspan(ranks.iloc[0], ranks.iloc[0] + cd, color="orange", alpha=0.25, label=f"within CD={cd:.2f} of the best")
    ax.set_xlabel("mean rank of station Brier score (lower is better)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "critical_difference.png", dpi=130)

    # McNemar between the top calibrated models and the Markov chain
    from scipy.stats import chi2

    mc = []
    top = [*list(main_tab[main_tab["calibrated"]]["model"].head(4)), "markov1"]
    for i, a in enumerate(top):
        for b in top[i + 1:]:
            fa, fb = t[a] >= thr[a], t[b] >= thr[b]
            ca, cb = (fa == y.astype(bool)), (fb == y.astype(bool))
            n01, n10 = int((~ca & cb).sum()), int((ca & ~cb).sum())
            stat_ = (abs(n01 - n10) - 1) ** 2 / max(n01 + n10, 1)
            mc.append({"a": a, "b": b, "a_right_b_wrong": n10, "b_right_a_wrong": n01, "p": float(chi2.sf(stat_, 1))})
    pd.DataFrame(mc).round(6).to_csv(OUT / "test_mcnemar.csv", index=False)

    # predictor-source ablation (stage 6)
    ay, aref = arms["y"].to_numpy(), arms["climatology"].to_numpy()
    ab = []
    for period, mask in (("2015-2024", np.ones(len(arms), bool)), ("2015-2020", (arms["date"] <= "2020-12-31").to_numpy())):
        bl = cv.block_ids(arms.loc[mask, "date"])
        base_p = np.clip(arms.loc[mask, "R_cal"], cv.EPS, 1 - cv.EPS)
        for arm in [c for c in arms.columns if c.endswith("_cal")]:
            name = arm[:-4]
            if (period == "2015-2024" and "IMDAA" in name) or ("ALL" in name and period == "2015-2024"):
                continue
            p = np.clip(arms.loc[mask, arm], cv.EPS, 1 - cv.EPS)
            s = cv.score(ay[mask], p, aref[mask])
            g, lo, hi = cv.block_bootstrap(bl, ((p - ay[mask]) ** 2).to_numpy(), ((base_p - ay[mask]) ** 2).to_numpy())
            ab.append({"period": period, "arm": name, "bss_vs_clim": s["bss"], "brier": s["brier"],
                       "auc": s["auc"], "gain_over_R": g,
                       "gain_lo": lo, "gain_hi": hi})
    pd.DataFrame(ab).round(5).to_csv(OUT / "test_ablation.csv", index=False)
    print(pd.DataFrame(ab).round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
