"""Stage 43 (Phase 6, E2): does the model ranking survive a change of predictor source?

Eight models (fixed settings from the primary-set tuning) on the development folds with feature
sets R, R+ERA5, R+POWER and R+IMDAA, all on identical rows and folds. Reports out-of-fold Brier per
model and source, the rank of each model within each source, Kendall tau between sources and the
Friedman test over the five folds. Development folds only; the test years are not read.
Outputs: reports/results/ranking_stability.csv, ranking_stability_tau.csv
"""

from __future__ import annotations

import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, kendalltau

from indiarain.config import DATA_PROCESSED, ROOT
from indiarain.evaluation import cv
from indiarain.features.sets import feature_set
from indiarain.models import zoo

warnings.filterwarnings("ignore")
OUT = ROOT / "reports" / "results"
SETS = ["R", "R+ERA5", "R+POWER", "R+IMDAA"]
MODELS = ["logistic_l2", "svm_rbf", "mlp", "extra_trees", "rf", "hist_gb", "xgboost", "lightgbm"]


def main() -> int:
    df = pd.read_parquet(DATA_PROCESSED / "features_v2.parquet")
    df = df[df["y"].notna() & (df["date"] <= cv.DEV_END)].reset_index(drop=True)
    y = df["y"].to_numpy()
    tuned = json.loads((OUT / "tuned_params.json").read_text())
    masks = cv.fold_masks(df["date"])
    rows = []
    for fs in SETS:
        feats = feature_set(fs, list(df.columns))
        for name in MODELS:
            t0 = time.time()
            cols = zoo.columns_for(name, feats)
            fold_brier = []
            for tr, va in masks:
                m = zoo.make(name, tuned.get(name, {}), 0).fit(df.loc[tr, cols].to_numpy(np.float32), y[tr])
                p = m.predict_proba(df.loc[va, cols].to_numpy(np.float32))[:, 1]
                fold_brier.append(float(np.mean((p - y[va]) ** 2)))
            rows.append({"features": fs, "model": name, "brier": float(np.mean(fold_brier)),
                         **{f"fold{i + 1}": b for i, b in enumerate(fold_brier)}})
            print(rows[-1]["features"], name, round(rows[-1]["brier"], 5), f"{time.time() - t0:.0f}s", flush=True)
            pd.DataFrame(rows).round(5).to_csv(OUT / "ranking_stability.csv", index=False)
    res = pd.DataFrame(rows)
    piv = res.pivot(index="model", columns="features", values="brier")
    ranks = piv.rank()
    taus = []
    for i, a in enumerate(SETS):
        for b in SETS[i + 1:]:
            tau, p = kendalltau(ranks[a], ranks[b])
            taus.append({"a": a, "b": b, "kendall_tau": tau, "p": p})
    pd.DataFrame(taus).round(4).to_csv(OUT / "ranking_stability_tau.csv", index=False)
    print(ranks.sort_values("R+ERA5").to_string())
    print(pd.DataFrame(taus).round(3).to_string(index=False))
    for fs in SETS:
        sub = res[res["features"] == fs].set_index("model")[[f"fold{i}" for i in range(1, 6)]]
        stat, p = friedmanchisquare(*[sub.loc[m] for m in MODELS])
        print(f"{fs}: Friedman over folds chi2={stat:.1f} p={p:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
