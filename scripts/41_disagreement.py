"""Stage 41 (Phase 8): where do the models disagree, and does disagreement mean error?

Uses the calibrated test predictions of the frozen models (never refits). Contents:
  * spread (std of probabilities across models) versus error, by spread decile;
  * does spread add to the error forecast beyond p(1-p)? (logistic regression on |error|);
  * Cohen's kappa between binary forecasts (each at its development HSS-optimal threshold), with
    hierarchical clustering of the models;
  * error overlap: double-fault, Yule's Q and the disagreement measure for every pair;
  * the 25 days of maximum disagreement as case studies.
Outputs (reports/results): disagreement_deciles.csv, disagreement_pairs.csv, disagreement_cases.csv,
disagreement_regression.csv; reports/figures/model_dendrogram.png
"""

from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression

from indiarain.config import ROOT

OUT = ROOT / "reports" / "results"
FIG = ROOT / "reports" / "figures"


def kappa(a: np.ndarray, b: np.ndarray) -> float:
    po = np.mean(a == b)
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    t = pd.read_parquet(OUT / "test_preds.parquet")
    cfg = json.loads((OUT / "frozen_config.json").read_text())
    y = t["y"].to_numpy().astype(bool)
    models = [c[:-4] for c in t.columns if c.endswith("_cal") and c[:-4] not in ("stack", "vote_gbm")]
    probs = np.column_stack([t[m + "_cal"].to_numpy() for m in models])
    mean, spread = probs.mean(1), probs.std(1)

    err = np.abs(mean - y)
    dec = pd.qcut(spread, 10, labels=False, duplicates="drop")
    rows = []
    for d in np.unique(dec):
        m = dec == d
        rows.append({"spread_decile": int(d), "mean_spread": spread[m].mean(), "mean_abs_error": err[m].mean(),
                     "brier_of_mean": float(np.mean((mean[m] - y[m]) ** 2)), "wet_rate": y[m].mean(), "n": int(m.sum())})
    pd.DataFrame(rows).round(4).to_csv(OUT / "disagreement_deciles.csv", index=False)
    corr = float(pd.Series(spread).corr(pd.Series(err), method="spearman"))
    print(f"Spearman(spread, |error|) = {corr:.3f}")
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    # does spread explain error once p(1-p) is known? (target: forecast is badly wrong, |p-y| > 0.5)
    bad = (err > 0.5).astype(int)
    x1 = np.column_stack([mean * (1 - mean)])
    x2 = np.column_stack([mean * (1 - mean), spread])
    from sklearn.metrics import roc_auc_score

    a1 = roc_auc_score(bad, LogisticRegression().fit(x1, bad).predict_proba(x1)[:, 1])
    a2 = roc_auc_score(bad, LogisticRegression().fit(x2, bad).predict_proba(x2)[:, 1])
    pd.DataFrame([{"predictors": "p(1-p)", "auc_for_wrong_side": a1},
                  {"predictors": "p(1-p) + spread", "auc_for_wrong_side": a2}]).round(4).to_csv(
        OUT / "disagreement_regression.csv", index=False)
    print(f"AUC for 'forecast on the wrong side': p(1-p) {a1:.4f}; + spread {a2:.4f}")

    thr = cfg["thresholds"]
    bins = {m: probs[:, i] >= thr.get(m, 0.5) for i, m in enumerate(models)}
    n = len(models)
    kap = np.eye(n)
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            a, b = bins[models[i]], bins[models[j]]
            kap[i, j] = kap[j, i] = kappa(a, b)
            ca, cb = a == y, b == y
            n11, n00 = int((ca & cb).sum()), int((~ca & ~cb).sum())
            n10, n01 = int((ca & ~cb).sum()), int((~ca & cb).sum())
            q = (n11 * n00 - n01 * n10) / (n11 * n00 + n01 * n10)
            pairs.append({"a": models[i], "b": models[j], "kappa": kap[i, j], "yule_q": q,
                          "double_fault": n00 / len(y), "disagreement": (n01 + n10) / len(y)})
    pd.DataFrame(pairs).round(4).to_csv(OUT / "disagreement_pairs.csv", index=False)
    dist = squareform(1 - kap, checks=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    dendrogram(linkage(dist, "average"), labels=models, ax=ax, leaf_rotation=60)
    ax.set_ylabel("1 - kappa (binary forecasts at their own thresholds)")
    fig.tight_layout()
    fig.savefig(FIG / "model_dendrogram.png", dpi=130)

    top = np.argsort(-spread)[:25]
    cases = t.iloc[top][["station", "date", "y", "y_mm"]].copy()
    cases["spread"] = spread[top]
    cases["mean_prob"] = mean[top]
    for i, m in enumerate(models):
        cases[m] = probs[top, i]
    cases.round(3).to_csv(OUT / "disagreement_cases.csv", index=False)
    print("lowest kappa pair:", min(pairs, key=lambda r: r["kappa"]))
    print("highest kappa pair:", max(pairs, key=lambda r: r["kappa"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
