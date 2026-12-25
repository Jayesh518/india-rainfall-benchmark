"""Stage 57 (Phase 16): fit the live-compatible models for horizons 1-5 and save predictions.

Protocol (conf/protocol.yaml, 2026-12-25): train on rows up to 2014-12-01; isotonic calibration from
a 2012-2014 holdout of models fitted on rows before 2011-12-01; refit on all development rows;
predict the test years 2015-2024 once. Output per (horizon, model):
reports/results/live_preds/h{h}_{model}.parquet with split hold/test, y, raw, cal.
Resumable: existing files are skipped.   usage: 57_live_benchmark.py --tier A|B [--h 1 2 ...]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from indiarain.config import DATA_PROCESSED, ROOT
from indiarain.evaluation import cv
from indiarain.live import features as lf
from indiarain.models import zoo

warnings.filterwarnings("ignore")
OUT = ROOT / "reports" / "results" / "live_preds"
TRAIN_END = pd.Timestamp("2014-12-01")
HOLD_START, HOLD_FIT_END = pd.Timestamp("2012-01-01"), pd.Timestamp("2011-12-01")
TEST_START, TEST_END = pd.Timestamp("2015-01-01"), pd.Timestamp("2024-12-31")
TIER_A = ["logistic_l2", "lightgbm", "xgboost", "catboost", "hist_gb", "rf", "mlp"]
TIER_B = ["elasticnet", "lda", "extra_trees", "knn", "ebm", "adaboost", "svm_rbf"]
STOCHASTIC = {"mlp", "adaboost", "hist_gb", "lightgbm", "xgboost", "catboost", "rf", "extra_trees"}
SEEDS = 3


def columns(df: pd.DataFrame, h: int) -> list[str]:
    cols = [c for c in lf.feature_columns(df) if not (c.startswith("c_normal_h") and c != f"c_normal_h{h}")]
    return cols


def fit_pred(name, params, x, y, xp):
    seeds = range(SEEDS) if name in STOCHASTIC else [0]
    ps = [zoo.make(name, params, s).fit(x, y).predict_proba(xp)[:, 1] for s in seeds]
    return np.mean(ps, axis=0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="A")
    ap.add_argument("--h", type=int, nargs="*")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(DATA_PROCESSED / "live_features.parquet")
    tuned = json.loads((ROOT / "reports" / "results" / "tuned_params.json").read_text())
    if a.tier == "A":
        models, horizons = TIER_A, lf.HORIZONS
    else:
        models, horizons = TIER_B, (1, 3, 5)
    for h in a.h or horizons:
        d = df[df[f"y{h}"].notna()].reset_index(drop=True)
        base = columns(d, h)
        d = d.rename(columns={f"c_normal_h{h}": "c_normal"})
        feats = [("c_normal" if c == f"c_normal_h{h}" else c) for c in base]
        y = d[f"y{h}"].to_numpy()
        fit_a = (d["date"] < HOLD_FIT_END).to_numpy()
        hold = ((d["date"] >= HOLD_START) & (d["date"] <= TRAIN_END)).to_numpy()
        dev = (d["date"] <= TRAIN_END).to_numpy()
        test = ((d["date"] >= TEST_START) & (d["date"] <= TEST_END)).to_numpy()
        for name in models:
            f = OUT / f"h{h}_{name}.parquet"
            if f.exists():
                continue
            t0 = time.time()
            cols = zoo.columns_for(name, feats)
            x = d[cols].to_numpy(np.float32)
            params = tuned.get(name)
            p_hold = fit_pred(name, params, x[fit_a], y[fit_a], x[hold])
            iso = IsotonicRegression(out_of_bounds="clip", y_min=cv.EPS, y_max=1 - cv.EPS).fit(p_hold, y[hold])
            p_test = fit_pred(name, params, x[dev], y[dev], x[test])
            out = pd.concat([
                pd.DataFrame({"split": "hold", "station": d.loc[hold, "station"].to_numpy(), "date": d.loc[hold, "date"].to_numpy(),
                              "y": y[hold], "raw": p_hold, "cal": iso.predict(p_hold)}),
                pd.DataFrame({"split": "test", "station": d.loc[test, "station"].to_numpy(), "date": d.loc[test, "date"].to_numpy(),
                              "y": y[test], "raw": p_test, "cal": iso.predict(p_test)}),
            ])
            out.to_parquet(f, index=False)
            brier = float(np.mean((out.loc[out.split == "test", "cal"] - out.loc[out.split == "test", "y"]) ** 2))
            print(f"h{h} {name:12s} test brier {brier:.4f}  {time.time() - t0:5.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
