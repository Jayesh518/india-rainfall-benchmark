"""Stage 38 (Phases 5-6): refit every frozen model on 2001-2014 and predict the test years once.

Run only after the development benchmark (stage 36), the baselines (35) and the ablation arm
OOF files are final. It writes predictions, never scores; scoring is stage 39 and may be re-run
freely, but this script must not be re-run with changed models (protocol: test scored once).

Training rows end on 2014-12-01 (30-day purge before the test years). Stochastic learners are
averaged over 5 seeds. Calibration is isotonic regression fitted on each model's development
out-of-fold predictions. Outputs (reports/results):
  test_preds.parquet      station, date, y, y_mm, and raw + calibrated probabilities per model
  test_preds_arms.parquet the same for the feature-set ablation arms (LightGBM)
  frozen_config.json      everything needed to reproduce the run
"""

from __future__ import annotations

import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.isotonic import IsotonicRegression

from indiarain.config import DATA_INTERIM, DATA_PROCESSED, RAINY_DAY_MM, ROOT, STATIONS
from indiarain.evaluation import cv
from indiarain.features.sets import IMDAA_SETS, feature_set
from indiarain.models import zoo
from indiarain.models.baselines import BASELINES

warnings.filterwarnings("ignore")
OUT = ROOT / "reports" / "results"
TRAIN_END = pd.Timestamp("2014-12-01")
TEST_START, TEST_END = pd.Timestamp("2015-01-01"), pd.Timestamp("2024-12-31")
SEEDS = 5
STOCHASTIC = {"mlp", "adaboost", "bagging", "hist_gb", "lightgbm", "xgboost", "catboost", "rf",
              "extra_trees", "tree"}
ARMS = ["R", "R+ERA5", "R+POWER", "R+ERA5+POWER", "R+IMDAA", "R+ALL",
        "R+ERA5_late", "R+POWER_late", "R+ERA5+POWER_late", "R+IMDAA_late", "R+ALL_late"]


def fit_predict(name, params, df, feats, tr, te, seed):
    cols = zoo.columns_for(name, feats)
    m = zoo.make(name, params, seed).fit(df.loc[tr, cols].to_numpy(np.float32), df.loc[tr, "y"].to_numpy())
    return m.predict_proba(df.loc[te, cols].to_numpy(np.float32))[:, 1]


def seeded(name, params, df, feats, tr, te):
    seeds = range(SEEDS) if name in STOCHASTIC else [0]
    return np.mean([fit_predict(name, params, df, feats, tr, te, s) for s in seeds], axis=0)


def calibrate(oof_file, raw_test):
    """Isotonic on development out-of-fold predictions, plus the HSS-optimal threshold."""
    o = pd.read_parquet(oof_file).dropna(subset=["p"])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=cv.EPS, y_max=1 - cv.EPS).fit(o["p"], o["y"])
    thr = cv.best_hss_threshold(o["y"].to_numpy(), iso.predict(o["p"]))
    return iso.predict(raw_test), thr


def baseline_station(st, hist, name, start):
    h = hist.reset_index(drop=True)
    dates = h["date"]
    train = ((dates >= pd.Timestamp(f"{start}-01-01")) & (dates <= TRAIN_END)).to_numpy()
    val = ((dates >= TEST_START) & (dates <= TEST_END)).to_numpy()
    p = BASELINES[name](h, train, val)
    return pd.DataFrame({"station": st, "date": dates[val].to_numpy(), name: p})


def main() -> int:
    df = pd.read_parquet(DATA_PROCESSED / "features_v2.parquet")
    df = df[df["y"].notna()].reset_index(drop=True)
    tr = (df["date"] <= TRAIN_END).to_numpy()
    te = ((df["date"] >= TEST_START) & (df["date"] <= TEST_END)).to_numpy()
    cols = list(df.columns)
    primary = feature_set("R+ERA5+POWER", cols)
    tuned = json.loads((OUT / "tuned_params.json").read_text())
    best = pd.read_csv(OUT / "baselines_dev_best.csv")
    test = df.loc[te, ["station", "date", "y", "y_mm"]].reset_index(drop=True)
    thresholds = {}

    # reference forecast: station day-of-year climatology of the development period
    test["climatology"] = cv.climatology(df[tr], df[te])
    t0 = time.time()

    # M0 baselines on D1 only, with their development-chosen training windows
    names = sorted(s.name for s in STATIONS if s.name != "Port Blair")
    rain = pd.read_parquet(DATA_INTERIM / "d1_station_rain.parquet")
    rain["date"] = pd.to_datetime(rain["date"])
    rain = rain.sort_values(["station", "date"])
    hist = {}
    for st in names:
        h = rain[rain["station"] == st].reset_index(drop=True)
        h["wet"] = (h["rain_mm"] >= RAINY_DAY_MM).astype(float)
        h["y"] = h["wet"].shift(-1)
        hist[st] = h
    for _, row in best.iterrows():
        name, start = row["baseline"], int(row["train_from"])
        part = pd.concat(Parallel(n_jobs=8)(delayed(baseline_station)(st, hist[st], name, start) for st in names))
        test = test.merge(part, on=["station", "date"], how="left")
        print(f"baseline {name:<18} from {start}  {time.time() - t0:5.0f}s", flush=True)

    # Phase 5 models on the primary feature set
    for f in sorted((OUT / "dev_oof").glob("*.parquet")):
        name = f.stem
        if name in ("vote_gbm", "stack"):
            continue
        raw = seeded(name, tuned.get(name, {}), df, primary, tr, te)
        cal, thr = calibrate(f, raw)
        test[name], test[name + "_cal"], thresholds[name] = raw, cal, thr
        print(f"model {name:<14} {time.time() - t0:5.0f}s", flush=True)

    gbm = [m for m in ("lightgbm", "xgboost", "catboost", "hist_gb") if m in test]
    test["vote_gbm"] = test[gbm].mean(axis=1)
    test["vote_gbm_cal"], thresholds["vote_gbm"] = calibrate(OUT / "dev_oof" / "vote_gbm.parquet", test["vote_gbm"].to_numpy())
    base_models = [m for m in ("lightgbm", "xgboost", "catboost", "rf", "logistic_l2", "hist_gb") if m in test]
    from sklearn.linear_model import LogisticRegression

    def logit(p):
        p = np.clip(p, 1e-4, 1 - 1e-4)
        return np.log(p / (1 - p))

    oofs = {m: pd.read_parquet(OUT / "dev_oof" / f"{m}.parquet") for m in base_models}
    ok = ~np.isnan(oofs[base_models[0]]["p"].to_numpy())
    meta = LogisticRegression(C=1.0).fit(np.column_stack([logit(oofs[m]["p"].to_numpy()[ok]) for m in base_models]),
                                         oofs[base_models[0]]["y"].to_numpy()[ok])
    test["stack"] = meta.predict_proba(np.column_stack([logit(test[m].to_numpy()) for m in base_models]))[:, 1]
    test["stack_cal"], thresholds["stack"] = calibrate(OUT / "dev_oof" / "stack.parquet", test["stack"].to_numpy())
    test.to_parquet(OUT / "test_preds.parquet", index=False)
    print("main predictions saved", flush=True)

    # Phase 6 ablation arms: LightGBM with its tuned parameters on each feature set
    arm_preds = df.loc[te, ["station", "date", "y", "y_mm"]].reset_index(drop=True)
    arm_preds["climatology"] = test["climatology"]
    for arm in ARMS:
        feats = list(feature_set(arm, cols))
        oof_file = OUT / "dev_oof_arms" / f"{arm}.parquet"
        raw = seeded("lightgbm", tuned.get("lightgbm", {}), df, feats, tr, te)
        cal, thr = calibrate(oof_file, raw)
        arm_preds[arm], arm_preds[arm + "_cal"], thresholds["arm:" + arm] = raw, cal, thr
        print(f"arm {arm:<20} {time.time() - t0:5.0f}s", flush=True)
    arm_preds.to_parquet(OUT / "test_preds_arms.parquet", index=False)

    (OUT / "frozen_config.json").write_text(json.dumps({
        "train_end": str(TRAIN_END.date()), "test": [str(TEST_START.date()), str(TEST_END.date())],
        "seeds": SEEDS, "primary_features": primary, "tuned_params": tuned,
        "baseline_windows": best[["baseline", "train_from"]].to_dict("records"),
        "thresholds": thresholds, "imdaa_arms_limited_to_2020": sorted(IMDAA_SETS)}, indent=1))
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
