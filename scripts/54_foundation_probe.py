"""Stage 54 (Phase 12, E7): does a frozen weather foundation model add skill beyond the station predictors?

Five LightGBM arms, identical rows and settings (tuned parameters from stage 36), differing only in the
extra gridded-ERA5 features appended to the primary set (rain history + ERA5 + POWER, 21 UTC cut-off):
  base           no extra features
  rawgrid        16 PCA components of the raw standardised 5.625 degree fields over the India box
                 (control: same gridded data, no pretrained model)
  climax_india   16 PCA components of frozen ClimaX encoder tokens over the India box
  climax_global  16 PCA components of frozen ClimaX tokens averaged over the globe
  climax_both    both ClimaX sets
Embeddings for the forecast issued on day t come from the 18 UTC analysis of day t-1 (stage 53).
Rows: gridded ERA5 from WeatherBench2 ends 2023-01-10, so the test comparison covers 2015-2022.
Development: five expanding folds inside 2001-2014 (out-of-fold). Test: fit on rows to 2014-12-01,
3 seeds, isotonic calibration from the development out-of-fold forecasts, one pass over 2015-2022.
All five arms were fixed before any test number was seen. Outputs (reports/results):
foundation_dev.csv, foundation_test.csv
"""

from __future__ import annotations

import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from indiarain.config import DATA_INTERIM, DATA_PROCESSED, ROOT
from indiarain.evaluation import cv
from indiarain.features.sets import feature_set
from indiarain.models import zoo

warnings.filterwarnings("ignore")
OUT = ROOT / "reports" / "results"
TRAIN_END = pd.Timestamp("2014-12-01")
TEST_END = pd.Timestamp("2022-12-31")
ARMS = {"base": [], "rawgrid": ["rawgrid"], "climax_india": ["climax_india"], "climax_global": ["climax_global"],
        "climax_both": ["climax_india", "climax_global"]}


def main() -> int:
    df = pd.read_parquet(DATA_PROCESSED / "features_v2.parquet")
    df = df[df["y"].notna() & (df["date"] <= TEST_END)].reset_index(drop=True)
    emb = pd.read_parquet(DATA_INTERIM / "climax_embed.parquet")
    emb["date"] = emb["date"] + pd.Timedelta(days=1)  # analysis of day t-1 is used on issue day t
    df = df.merge(emb, on="date", how="inner").sort_values(["station", "date"]).reset_index(drop=True)
    base_cols = feature_set("R+ERA5+POWER", [c for c in df.columns if not c.startswith(("climax_", "rawgrid_"))])
    tuned = json.loads((OUT / "tuned_params.json").read_text())["lightgbm"]
    y = df["y"].to_numpy()
    dev = (df["date"] <= cv.DEV_END).to_numpy()
    tr_final = (df["date"] <= TRAIN_END).to_numpy()
    te = (df["date"] >= "2015-01-01").to_numpy()
    dd = df[dev].reset_index(drop=True)
    clim = np.full(len(dd), np.nan)
    for tr, va in cv.fold_masks(dd["date"]):
        clim[va] = cv.climatology(dd[tr], dd[va])
    ok = ~np.isnan(clim)
    test_clim = cv.climatology(df[tr_final], df[te])
    blocks = cv.block_ids(df.loc[te, "date"])
    dev_rows, test_rows, test_p = [], [], {}
    for arm, extra in ARMS.items():
        cols = base_cols + [c for e in extra for c in df.columns if c.startswith(e + "_")]
        x = df[cols].to_numpy(np.float32)
        oof = cv.run_cv(lambda tr, va: zoo.make("lightgbm", tuned, 0).fit(x[dev][tr], y[dev][tr])  # noqa: B023 (called at once)
                        .predict_proba(x[dev][va])[:, 1], dd["date"])  # noqa: B023
        s = cv.score(y[dev][ok], oof[ok], clim[ok])
        dev_rows.append({"arm": arm, "n_features": len(cols), "brier": s["brier"], "bss": s["bss"], "auc": s["auc"]})
        print("dev", dev_rows[-1], flush=True)
        o = pd.DataFrame({"p": oof, "y": y[dev]}).dropna()
        iso = IsotonicRegression(out_of_bounds="clip", y_min=cv.EPS, y_max=1 - cv.EPS).fit(o["p"], o["y"])
        raw = np.mean([zoo.make("lightgbm", tuned, sd).fit(x[tr_final], y[tr_final]).predict_proba(x[te])[:, 1]
                       for sd in range(3)], axis=0)
        test_p[arm] = np.clip(iso.predict(raw), cv.EPS, 1 - cv.EPS)
        st = cv.score(y[te], test_p[arm], test_clim)
        test_rows.append({"arm": arm, "brier": st["brier"], "bss": st["bss"], "auc": st["auc"], "ece": st["ece"]})
        print("test", test_rows[-1], flush=True)
    yt = y[te]
    for r in test_rows:
        g, lo, hi = cv.block_bootstrap(blocks, (test_p[r["arm"]] - yt) ** 2, (test_p["base"] - yt) ** 2)
        r.update({"gain_over_base": g, "lo": lo, "hi": hi})
    for r in test_rows:
        if r["arm"].startswith("climax"):
            g, lo, hi = cv.block_bootstrap(blocks, (test_p[r["arm"]] - yt) ** 2, (test_p["rawgrid"] - yt) ** 2)
            r.update({"gain_over_rawgrid": g, "lo_rawgrid": lo, "hi_rawgrid": hi})
    pd.DataFrame(dev_rows).round(5).to_csv(OUT / "foundation_dev.csv", index=False)
    res = pd.DataFrame(test_rows).round(5)
    res.to_csv(OUT / "foundation_test.csv", index=False)
    print(res.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
