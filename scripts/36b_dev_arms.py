"""Stage 36b (Phase 6 prep): development out-of-fold predictions for every ablation arm.

LightGBM with its tuned parameters (stage 36) on each feature set, five development folds.
These files calibrate the arms in stage 38. Test years are never read.
Output: reports/results/dev_oof_arms/<arm>.parquet, dev_arms.csv
"""

from __future__ import annotations

import json
import sys
import time
import warnings

import numpy as np
import pandas as pd

from indiarain.config import DATA_PROCESSED, ROOT
from indiarain.evaluation import cv
from indiarain.features.sets import feature_set
from indiarain.models import zoo

warnings.filterwarnings("ignore")
OUT = ROOT / "reports" / "results"
ARMS = ["R", "R+ERA5", "R+POWER", "R+ERA5+POWER", "R+IMDAA", "R+ALL",
        "R+ERA5_late", "R+POWER_late", "R+ERA5+POWER_late", "R+IMDAA_late", "R+ALL_late"]


def main() -> int:
    (OUT / "dev_oof_arms").mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(DATA_PROCESSED / "features_v2.parquet")
    df = df[df["y"].notna() & (df["date"] <= cv.DEV_END)].reset_index(drop=True)
    y = df["y"].to_numpy()
    params = json.loads((OUT / "tuned_params.json").read_text()).get("lightgbm", {})
    clim = np.full(len(df), np.nan)
    for tr, va in cv.fold_masks(df["date"]):
        clim[va] = cv.climatology(df[tr], df[va])
    ok = ~np.isnan(clim)
    rows = []
    for arm in ARMS:
        t0 = time.time()
        feats = feature_set(arm, list(df.columns))

        def fp(tr, va, feats=feats):
            m = zoo.make("lightgbm", params, 0).fit(df.loc[tr, feats].to_numpy(np.float32), y[tr])
            return m.predict_proba(df.loc[va, feats].to_numpy(np.float32))[:, 1]

        oof = cv.run_cv(fp, df["date"])
        pd.DataFrame({"station": df["station"], "date": df["date"], "y": y, "p": oof}).to_parquet(
            OUT / "dev_oof_arms" / f"{arm}.parquet", index=False)
        s = cv.score(y[ok], oof[ok], clim[ok])
        rows.append({"arm": arm, "n_features": len(feats), "bss": s["bss"], "brier": s["brier"], "auc": s["auc"]})
        print(rows[-1], f"{time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).round(5).to_csv(OUT / "dev_arms.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
