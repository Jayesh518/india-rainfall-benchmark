"""Stage 60 (Phase 16): refit the Tier A models exactly as stage 57 and save them for serving.

Calibrators and the stack are rebuilt from stage 57's saved holdout predictions, so the live
numbers come from the same procedure as the scored test predictions. Output models/live/h{h}.joblib
(git-ignored).
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from indiarain.config import DATA_PROCESSED, ROOT
from indiarain.evaluation import cv
from indiarain.live import features as lf
from indiarain.models import zoo

warnings.filterwarnings("ignore")


def _stage(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    bench, scores = _stage("57_live_benchmark"), _stage("59_live_scores")
    out_dir = ROOT / "models" / "live"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(DATA_PROCESSED / "live_features.parquet")
    tuned = json.loads((ROOT / "reports" / "results" / "tuned_params.json").read_text())
    for h in lf.HORIZONS:
        t0 = time.time()
        d = df[df[f"y{h}"].notna()].reset_index(drop=True)
        cols_h = bench.columns(d, h)
        d = d.rename(columns={f"c_normal_h{h}": "c_normal"})
        feats = [("c_normal" if c == f"c_normal_h{h}" else c) for c in cols_h]
        y = d[f"y{h}"].to_numpy()
        dev = (d["date"] <= bench.TRAIN_END).to_numpy()
        models, hold = {}, {}
        for name in bench.TIER_A:
            cols = zoo.columns_for(name, feats)
            x = d.loc[dev, cols].to_numpy(np.float32)
            seeds = range(bench.SEEDS) if name in bench.STOCHASTIC else [0]
            est = [zoo.make(name, tuned.get(name), s).fit(x, y[dev]) for s in seeds]
            p = pd.read_parquet(bench.OUT / f"h{h}_{name}.parquet")
            p = p[p["split"] == "hold"].set_index(["station", "date"])
            iso = IsotonicRegression(out_of_bounds="clip", y_min=cv.EPS, y_max=1 - cv.EPS).fit(p["raw"], p["y"])
            models[name], hold[name] = {"columns": cols, "estimators": est, "iso": iso}, p
        order = scores.STACK_BASE
        idx = hold[order[0]].index
        for m in order:
            idx = idx.intersection(hold[m].index)
        zm = np.column_stack([scores.logit(hold[m].loc[idx, "raw"].to_numpy()) for m in order])
        yh = hold[order[0]].loc[idx, "y"].to_numpy()
        meta = LogisticRegression(C=1.0, max_iter=500).fit(zm, yh)
        meta_iso = IsotonicRegression(out_of_bounds="clip", y_min=cv.EPS, y_max=1 - cv.EPS).fit(meta.predict_proba(zm)[:, 1], yh)
        joblib.dump({"models": models, "meta": meta, "meta_iso": meta_iso, "stack_order": order, "vote": scores.VOTE},
                    out_dir / f"h{h}.joblib", compress=3)
        print(f"h{h} saved {(out_dir / f'h{h}.joblib').stat().st_size / 1e6:.0f} MB in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
