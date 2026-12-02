"""Stage 44 (Phase 5): AdaBoost, added after the frozen fit (post-hoc addition, logged in conf/protocol.yaml).

AdaBoost was dropped from stage 36 for run time. Here it runs with fixed, untuned settings
(depth-3 trees, 100 rounds, learning rate 0.1, 30% of features per split) so it is fast enough.
Development out-of-fold predictions use the five folds in parallel; the final fit uses rows to
2014-12-01 and writes adaboost / adaboost_cal columns into test_preds.parquet. No settings were
chosen by looking at test scores; the test years are predicted once.
"""

from __future__ import annotations

import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import AdaBoostClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from indiarain.config import DATA_PROCESSED, ROOT
from indiarain.evaluation import cv
from indiarain.features.sets import feature_set
from indiarain.models import zoo

warnings.filterwarnings("ignore")
OUT = ROOT / "reports" / "results"
TRAIN_END = pd.Timestamp("2014-12-01")


def model():
    return make_pipeline(SimpleImputer(strategy="median"), AdaBoostClassifier(
        DecisionTreeClassifier(max_depth=3, min_samples_leaf=100, max_features=0.3, random_state=0),
        n_estimators=100, learning_rate=0.1, random_state=0))


def fit_pred(x, y, tr, te):
    return model().fit(x[tr], y[tr]).predict_proba(x[te])[:, 1]


def main() -> int:
    df = pd.read_parquet(DATA_PROCESSED / "features_v2.parquet")
    df = df[df["y"].notna()].reset_index(drop=True)
    feats = feature_set("R+ERA5+POWER", list(df.columns))
    cols = zoo.columns_for("adaboost", feats)
    x, y = df[cols].to_numpy(np.float32), df["y"].to_numpy()
    dev = (df["date"] <= cv.DEV_END).to_numpy()
    t0 = time.time()
    dd = df[dev].reset_index(drop=True)
    xd, yd = x[dev], y[dev]
    folds = cv.fold_masks(dd["date"])
    res = Parallel(n_jobs=5)(delayed(fit_pred)(xd, yd, tr, va) for tr, va in folds)
    oof = np.full(len(dd), np.nan)
    for (_, va), p in zip(folds, res, strict=True):
        oof[va] = p
    o = pd.DataFrame({"station": dd["station"], "date": dd["date"], "y": yd, "p": oof})
    o.to_parquet(OUT / "dev_oof" / "adaboost.parquet", index=False)
    ok = o.dropna(subset=["p"])
    print("dev brier", round(float(np.mean((ok["p"] - ok["y"]) ** 2)), 5), f"{time.time() - t0:.0f}s", flush=True)

    tr = (df["date"] <= TRAIN_END).to_numpy()
    te = ((df["date"] >= "2015-01-01") & (df["date"] <= "2024-12-31")).to_numpy()
    raw = fit_pred(x, y, tr, te)
    t = pd.read_parquet(OUT / "test_preds.parquet")
    key = df.loc[te, ["station", "date"]].reset_index(drop=True)
    key["adaboost"] = raw
    iso = IsotonicRegression(out_of_bounds="clip", y_min=cv.EPS, y_max=1 - cv.EPS).fit(ok["p"], ok["y"])
    key["adaboost_cal"] = iso.predict(raw)
    t = t.drop(columns=[c for c in ("adaboost", "adaboost_cal") if c in t]).merge(key, on=["station", "date"], how="left")
    t.to_parquet(OUT / "test_preds.parquet", index=False)
    print("final done", round(float(np.mean((raw - df.loc[te, "y"].to_numpy()) ** 2)), 5), f"{time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
