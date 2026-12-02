"""Stage 45 (Phase 9): score the frozen sequence models against the tabular models on the test years.

Same rows, same climatology reference and year-month block bootstrap as stage 39. Output:
reports/results/test_sequence.csv (Brier, BSS, AUC, ECE and paired gain over LightGBM and over
logistic regression, both calibrated).
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from indiarain.config import ROOT
from indiarain.evaluation import cv

OUT = ROOT / "reports" / "results"
SEQ = ["dlinear", "gru", "lstm", "tcn", "transformer"]


def main() -> int:
    t = pd.read_parquet(OUT / "test_preds.parquet")
    s = pd.read_parquet(OUT / "test_preds_seq.parquet").drop(columns=["y", "y_mm"])
    t = t.merge(s, on=["station", "date"], how="inner")
    g = OUT / "test_preds_graph.parquet"
    if g.exists():
        t = t.merge(pd.read_parquet(g).drop(columns=["y", "y_mm"]), on=["station", "date"], how="inner")
    y, ref = t["y"].to_numpy(), t["climatology"].to_numpy()
    blocks = cv.block_ids(t["date"])
    models = [m + "_cal" for m in SEQ] + [c for c in t.columns if c.startswith("g_") and c.endswith("_cal")] + ["lightgbm_cal", "stack_cal", "logistic_l2_cal", "adaboost_cal"]
    rows = []
    for m in models:
        p = np.clip(t[m].to_numpy(), cv.EPS, 1 - cv.EPS)
        sc = cv.score(y, p, ref)
        row = {"model": m, "n": len(t), "brier": sc["brier"], "bss_vs_clim": sc["bss"], "auc": sc["auc"],
               "logloss": sc["logloss"], "ece": sc["ece"]}
        for base in ("lightgbm_cal", "logistic_l2_cal"):
            pb = np.clip(t[base].to_numpy(), cv.EPS, 1 - cv.EPS)
            g, lo, hi = cv.block_bootstrap(blocks, (p - y) ** 2, (pb - y) ** 2)
            row[f"gain_over_{base[:-4]}"], row[f"lo_{base[:-4]}"], row[f"hi_{base[:-4]}"] = g, lo, hi
        rows.append(row)
    r = pd.DataFrame(rows).sort_values("brier").round(5)
    r.to_csv(OUT / "test_sequence.csv", index=False)
    print(r.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
