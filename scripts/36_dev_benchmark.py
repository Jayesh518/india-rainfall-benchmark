"""Stage 36 (Phase 5): main benchmark on the development folds (2001-2014), primary feature set.

1. Optuna tuning of the boosted models on folds 2 and 4 only (fixed budget, 20 trials, time cap).
2. Out-of-fold probabilities for every model on all five folds (resumable; one file per model).
3. Soft voting and stacking from the out-of-fold files; summary table with block-bootstrap intervals.
The 2015-2024 test years are never read. Outputs: reports/results/dev_benchmark.csv,
dev_oof/<model>.parquet, tuned_params.json
"""

from __future__ import annotations

import json
import sys
import time
import warnings

import numpy as np
import optuna
import pandas as pd

from indiarain.config import DATA_PROCESSED, ROOT
from indiarain.evaluation import cv
from indiarain.features.sets import PRIMARY, feature_set
from indiarain.models import zoo

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
OUT = ROOT / "reports" / "results"
OOF_DIR = OUT / "dev_oof"
TUNED = OUT / "tuned_params.json"
TUNE_FOLDS = (1, 3)
TUNE_TRIALS = {"lightgbm": 24, "xgboost": 16, "catboost": 10, "hist_gb": 16}
TUNE_SECONDS = {"lightgbm": 900, "xgboost": 900, "catboost": 1500, "hist_gb": 900}

# AdaBoost (sklearn, single-threaded depth-3 trees, 150 rounds) was dropped: over 40 min and unfinished on five folds.
ORDER = ["logistic_l2", "lda", "gnb", "qda", "tree", "logistic_l1", "elasticnet", "svm_linear",
         "svm_rbf", "mlp", "knn", "bagging", "hist_gb", "lightgbm", "xgboost",
         "catboost", "rf", "extra_trees", "ebm"]


def space(name: str, t: optuna.Trial) -> dict:
    if name == "lightgbm":
        return {"num_leaves": t.suggest_int("num_leaves", 8, 127, log=True),
                "learning_rate": t.suggest_float("learning_rate", 0.01, 0.1, log=True),
                "n_estimators": t.suggest_int("n_estimators", 200, 900),
                "min_child_samples": t.suggest_int("min_child_samples", 30, 400, log=True),
                "subsample": t.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": t.suggest_float("colsample_bytree", 0.2, 0.9),
                "reg_lambda": t.suggest_float("reg_lambda", 0.1, 50, log=True)}
    if name == "xgboost":
        return {"max_depth": t.suggest_int("max_depth", 3, 9),
                "learning_rate": t.suggest_float("learning_rate", 0.01, 0.1, log=True),
                "n_estimators": t.suggest_int("n_estimators", 200, 700),
                "min_child_weight": t.suggest_float("min_child_weight", 5, 100, log=True),
                "subsample": t.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": t.suggest_float("colsample_bytree", 0.2, 0.9),
                "reg_lambda": t.suggest_float("reg_lambda", 0.1, 50, log=True)}
    if name == "catboost":
        return {"depth": t.suggest_int("depth", 4, 8),
                "learning_rate": t.suggest_float("learning_rate", 0.02, 0.15, log=True),
                "iterations": t.suggest_int("iterations", 300, 800),
                "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 1, 30, log=True),
                "rsm": t.suggest_float("rsm", 0.3, 0.9)}
    return {"learning_rate": t.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "max_iter": t.suggest_int("max_iter", 150, 500),
            "max_leaf_nodes": t.suggest_int("max_leaf_nodes", 8, 63, log=True),
            "min_samples_leaf": t.suggest_int("min_samples_leaf", 30, 400, log=True),
            "l2": t.suggest_float("l2", 0.1, 50, log=True)}


def fit_predict_factory(df, feats, y, name, params, seed=0):
    cols = zoo.columns_for(name, feats)

    def fit_predict(tr, va):
        m = zoo.make(name, params, seed).fit(df.loc[tr, cols].to_numpy(np.float32), y[tr])
        return m.predict_proba(df.loc[va, cols].to_numpy(np.float32))[:, 1]

    return fit_predict


def tune(name, df, feats, y, params_store):
    if name in params_store or name not in TUNE_TRIALS:
        return params_store.get(name, {})
    masks = cv.fold_masks(df["date"])
    t0 = time.time()

    def objective(trial):
        params = space(name, trial)
        losses = []
        for k in TUNE_FOLDS:
            tr, va = masks[k]
            p = fit_predict_factory(df, feats, y, name, params)(tr, va)
            losses.append(np.mean((p - y[va]) ** 2))
        return float(np.mean(losses))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(objective, n_trials=TUNE_TRIALS[name], timeout=TUNE_SECONDS[name])
    params_store[name] = study.best_params
    TUNED.write_text(json.dumps(params_store, indent=1))
    print(f"tuned {name}: {len(study.trials)} trials, best Brier {study.best_value:.5f}, "
          f"{time.time() - t0:.0f}s {study.best_params}", flush=True)
    return study.best_params


def main() -> int:
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(DATA_PROCESSED / "features_v2.parquet")
    df = df[df["y"].notna() & (df["date"] <= cv.DEV_END)].reset_index(drop=True)
    y = df["y"].to_numpy()
    feats = feature_set(PRIMARY, list(df.columns))
    print(len(feats), "features,", len(df), "rows", flush=True)
    params_store = json.loads(TUNED.read_text()) if TUNED.exists() else {}

    for name in ORDER:
        f = OOF_DIR / f"{name}.parquet"
        if f.exists():
            continue
        t0 = time.time()
        try:
            params = tune(name, df, feats, y, params_store)
            oof = cv.run_cv(fit_predict_factory(df, feats, y, name, params), df["date"])
        except Exception as exc:  # keep the benchmark going; the failure is reported
            print(f"FAILED {name}: {str(exc)[:200]}", flush=True)
            continue
        pd.DataFrame({"station": df["station"], "date": df["date"], "y": y, "p": oof}).to_parquet(f, index=False)
        ok = ~np.isnan(oof)
        print(f"{name:<14} brier {np.mean((oof[ok] - y[ok]) ** 2):.5f}  {time.time() - t0:5.0f}s", flush=True)
    return summarise(df)


def summarise(df: pd.DataFrame) -> int:
    y = df["y"].to_numpy()
    clim = np.full(len(df), np.nan)
    for tr, va in cv.fold_masks(df["date"]):
        clim[va] = cv.climatology(df[tr], df[va])
    ok = ~np.isnan(clim)
    preds = {p.stem: pd.read_parquet(p)["p"].to_numpy() for p in sorted(OOF_DIR.glob("*.parquet"))
             if p.stem not in ("vote_gbm", "stack")}

    gbm = [m for m in ("lightgbm", "xgboost", "catboost", "hist_gb") if m in preds]
    if gbm:
        vote = np.mean([preds[m] for m in gbm], axis=0)
        pd.DataFrame({"station": df["station"], "date": df["date"], "y": y, "p": vote}).to_parquet(
            OOF_DIR / "vote_gbm.parquet", index=False)
        preds["vote_gbm"] = vote
        base = [m for m in ("lightgbm", "xgboost", "catboost", "rf", "logistic_l2", "hist_gb") if m in preds]
        stack = np.full(len(df), np.nan)
        masks = cv.fold_masks(df["date"])
        from sklearn.linear_model import LogisticRegression

        logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))  # noqa: E731
        z = np.column_stack([logit(preds[m]) for m in base])
        for k, (_, va) in enumerate(masks):
            earlier = np.zeros(len(df), bool)
            for _, v2 in masks[:k]:
                earlier |= v2
            if earlier.sum() < 1000:
                stack[va] = vote[va]  # first fold: no earlier out-of-fold data, fall back to the average
            else:
                meta = LogisticRegression(C=1.0).fit(z[earlier], y[earlier])
                stack[va] = meta.predict_proba(z[va])[:, 1]
        pd.DataFrame({"station": df["station"], "date": df["date"], "y": y, "p": stack}).to_parquet(
            OOF_DIR / "stack.parquet", index=False)
        preds["stack"] = stack

    blocks = cv.block_ids(df["date"])[ok]
    ref_loss = (clim[ok] - y[ok]) ** 2
    rows = []
    for name, p in preds.items():
        pp = p[ok]
        s = cv.score(y[ok], pp, clim[ok])
        _, lo, hi = cv.block_bootstrap(blocks, (np.clip(pp, cv.EPS, 1 - cv.EPS) - y[ok]) ** 2, ref_loss)
        rows.append({"model": name, "brier": s["brier"], "bss_vs_clim": s["bss"],
                     "gain_lo": lo, "gain_hi": hi, "logloss": s["logloss"], "auc": s["auc"],
                     "ece": s["ece"], "hss": s["hss"], "csi": s["csi"], "pod": s["pod"], "far": s["far"]})
    res = pd.DataFrame(rows).sort_values("brier")
    res.round(5).to_csv(OUT / "dev_benchmark.csv", index=False)
    print(res.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
