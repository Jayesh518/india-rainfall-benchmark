"""Stage 62 (Phase 17): EMOS-style post-processing of a multi-model ensemble. POST HOC.

No weather ensemble exists in this benchmark, so the "ensemble" is 8 calibrated models. A logistic
regression on the mean and spread of their logits plus season harmonics is fitted on development
out-of-fold rows and applied once to 2015-2024. Writes reports/results/emos.csv and emos_coef.csv.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from indiarain.config import ROOT
from indiarain.evaluation import cv

spec = importlib.util.spec_from_file_location("rl47", Path(__file__).with_name("47_rl_bandits.py"))
rl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rl)
OUT = ROOT / "reports" / "results"
NAMES = ["mean_logit", "spread_logit", "doy_sin", "doy_cos"]


def design(df: pd.DataFrame) -> np.ndarray:
    p = np.clip(df[rl.ARMS].to_numpy(), 1e-4, 1 - 1e-4)
    z = np.log(p / (1 - p))
    d = df["date"].dt.dayofyear.to_numpy() * 2 * np.pi / 365.25
    return np.column_stack([z.mean(1), z.std(1), np.sin(d), np.cos(d)])


def main() -> int:
    dev, te = rl.load()
    fit = LogisticRegression(C=1e4, max_iter=2000).fit(design(dev), dev["y"])
    y = te["y"].to_numpy()
    preds = {"emos": fit.predict_proba(design(te))[:, 1], "soft_vote": te[rl.ARMS].to_numpy().mean(1),
             "lightgbm": te["lightgbm"].to_numpy(), "stack": te["stack"].to_numpy()}
    blocks = cv.block_ids(te["date"])
    rows = []
    for name, p in preds.items():
        g, lo, hi = cv.block_bootstrap(blocks, (p - y) ** 2, (preds["stack"] - y) ** 2)
        rows.append({"method": name, "brier": np.mean((p - y) ** 2), "ece": cv.ece(y, p), "gain_over_stack": g, "lo": lo, "hi": hi})
    r = pd.DataFrame(rows).round(6)
    r.to_csv(OUT / "emos.csv", index=False)
    pd.DataFrame({"term": ["intercept", *NAMES], "coef": np.r_[fit.intercept_, fit.coef_[0]]}).to_csv(OUT / "emos_coef.csv", index=False)
    print(r.to_string(index=False))
    print(dict(zip(NAMES, fit.coef_[0].round(3), strict=True)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
