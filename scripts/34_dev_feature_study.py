"""Stage 34 (Phase 3): which feature groups earn their place? Development folds only (2001-2014).

LightGBM with fixed settings, out-of-fold Brier on the five validation folds, paired year-month
block bootstrap against the reference set. The 2015-2024 test years are never loaded.
Also answers the cut-off question: 21 UTC (primary) versus 02 UTC ('late') windows.
Outputs: reports/results/dev_feature_study.csv, dev_feature_study_oof.parquet
"""

from __future__ import annotations

import sys
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from indiarain.config import DATA_PROCESSED, ROOT
from indiarain.evaluation import cv

warnings.filterwarnings("ignore")
OUT = ROOT / "reports" / "results"


def cols(df: pd.DataFrame, *prefixes: str) -> list[str]:
    return [c for c in df.columns if c.startswith(prefixes)]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(DATA_PROCESSED / "features_v2.parquet")
    df = df[df["y"].notna() & (df["date"] <= cv.DEV_END)].reset_index(drop=True)
    y = df["y"].to_numpy()
    r, c, g, t = (cols(df, p) for p in ("r_", "c_", "g_", "t_"))
    base = r + c
    sets = {
        "rain_calendar": base,
        "rain_calendar+regional": base + g,
        "rain_calendar+indices": base + t,
        "R": base + g + t,
        "R+ERA5_cut21": base + g + t + cols(df, "e_"),
        "R+ERA5_late": base + g + t + cols(df, "le_"),
        "R+POWER_cut21": base + g + t + cols(df, "p_"),
        "R+POWER_late": base + g + t + cols(df, "lp_"),
        "R+ERA5+POWER_cut21": base + g + t + cols(df, "e_", "p_"),
        "R+ERA5+POWER_late": base + g + t + cols(df, "le_", "lp_"),
        "R+IMDAA_cut21": base + g + t + cols(df, "i_"),
        "R+IMDAA_late": base + g + t + cols(df, "li_"),
        "R+ERA5+POWER_cut21_no_rain_vars": base + g + t + [
            x for x in cols(df, "e_", "p_") if "rain" not in x],
    }
    clim = np.full(len(df), np.nan)
    for tr, va in cv.fold_masks(df["date"]):
        clim[va] = cv.climatology(df[tr], df[va])
    ok = ~np.isnan(clim)
    blocks = cv.block_ids(df["date"])[ok]
    loss_clim = (clim[ok] - y[ok]) ** 2

    store = {"station": df["station"][ok], "date": df["date"][ok], "y": y[ok], "climatology": clim[ok]}
    losses, rows = {}, []
    for name, feats in sets.items():
        t0 = time.time()
        feats = [f for f in feats if df[f].notna().any()]

        def fit_predict(tr, va, feats=feats):
            m = lgb.LGBMClassifier(
                n_estimators=400, learning_rate=0.04, num_leaves=31, min_child_samples=100,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0,
                n_jobs=12, verbose=-1, random_state=0,
            ).fit(df.loc[tr, feats], y[tr])
            return m.predict_proba(df.loc[va, feats])[:, 1]

        oof = cv.run_cv(fit_predict, df["date"])
        store[name] = oof[ok]
        loss = (oof[ok] - y[ok]) ** 2
        losses[name] = loss
        s = cv.score(y[ok], oof[ok], clim[ok])
        _, lo, _ = cv.block_bootstrap(blocks, loss, loss_clim)
        ref = losses.get("R")
        gain = cv.block_bootstrap(blocks, loss, ref) if ref is not None and name != "R" else (np.nan,) * 3
        rows.append({"features": name, "n_features": len(feats), "bss_vs_clim": s["bss"],
                     "bss_lo": 1 - (np.mean(loss_clim) - lo) / np.mean(loss_clim) if False else np.nan,
                     "brier": s["brier"], "auc": s["auc"], "logloss": s["logloss"],
                     "gain_over_R": gain[0], "gain_lo": gain[1], "gain_hi": gain[2],
                     "seconds": round(time.time() - t0)})
        print(rows[-1], flush=True)
        pd.DataFrame(rows).drop(columns="bss_lo").round(5).to_csv(OUT / "dev_feature_study.csv", index=False)
    pd.DataFrame(store).to_parquet(OUT / "dev_feature_study_oof.parquet", index=False)
    print(pd.DataFrame(rows).drop(columns="bss_lo").round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
