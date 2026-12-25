"""Stage 59 (Phase 16): score the live-compatible models by horizon.

Adds the baselines (day-of-year climatology, ERA5 wet-state Markov chain), the GBM soft vote and a
stack (logistic on the holdout raw logits). Reference for skill is climatology of the target day.
Writes reports/results/live_scores.csv and live_test_preds.parquet.
"""

from __future__ import annotations

import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from indiarain.config import DATA_PROCESSED, ROOT
from indiarain.evaluation import cv
from indiarain.live import features as lf

warnings.filterwarnings("ignore")
RES = ROOT / "reports" / "results"
PRED = RES / "live_preds"
STACK_BASE = ["logistic_l2", "lightgbm", "xgboost", "catboost", "hist_gb", "rf", "mlp"]
VOTE = ["lightgbm", "xgboost", "catboost", "hist_gb"]


def logit(p):
    p = np.clip(p, cv.EPS, 1 - cv.EPS)
    return np.log(p / (1 - p))


def main() -> int:
    feats = pd.read_parquet(DATA_PROCESSED / "live_features.parquet", columns=["station", "date", "e_rain_sum", "c_jjas"])
    clim = json.loads((RES / "live_climatology.json").read_text())
    rows, wide_all = [], []
    for h in lf.HORIZONS:
        files = {f.stem.split("_", 1)[1]: f for f in PRED.glob(f"h{h}_*.parquet")}
        if not files:
            continue
        frames = {m: pd.read_parquet(f) for m, f in files.items()}
        key = ["station", "date"]
        test = {m: d[d.split == "test"].set_index(key) for m, d in frames.items()}
        hold = {m: d[d.split == "hold"].set_index(key) for m, d in frames.items()}
        idx = test["lightgbm"].index
        for m in test:
            idx = idx.intersection(test[m].index)
        w = pd.DataFrame(index=idx)
        w["y"] = test["lightgbm"].loc[idx, "y"]
        for m in test:
            w[m] = test[m].loc[idx, "cal"]
        # baselines
        d0 = idx.get_level_values("date") + pd.Timedelta(days=h - 1)
        doy = np.minimum(d0.dayofyear.to_numpy(), 365) - 1
        w["climatology"] = [clim[s][k] for s, k in zip(idx.get_level_values("station"), doy, strict=True)]
        w["climatology"] = np.clip(w["climatology"], cv.EPS, 1 - cv.EPS)
        f = feats.set_index(key)
        wet_t = (f.loc[idx, "e_rain_sum"].to_numpy() >= 2.5)
        jj = f.loc[idx, "c_jjas"].to_numpy()
        hk = hold["lightgbm"].index
        wet_h, jj_h = (f.loc[hk, "e_rain_sum"].to_numpy() >= 2.5), f.loc[hk, "c_jjas"].to_numpy()
        yh = hold["lightgbm"].loc[hk, "y"].to_numpy()
        mk = np.zeros(len(idx))
        for a in (0, 1):
            for b in (0, 1):
                sel = (wet_h == a) & (jj_h == b)
                mk[(wet_t == a) & (jj == b)] = yh[sel].mean()
        w["wet_markov"] = np.clip(mk, cv.EPS, 1 - cv.EPS)
        # vote and stack
        w["vote_gbm"] = w[VOTE].mean(axis=1)
        sb = [m for m in STACK_BASE if m in hold]
        hidx = hold[sb[0]].index
        for m in sb:
            hidx = hidx.intersection(hold[m].index)
        xh = np.column_stack([logit(hold[m].loc[hidx, "raw"].to_numpy()) for m in sb])
        yh2 = hold[sb[0]].loc[hidx, "y"].to_numpy()
        meta = LogisticRegression(C=1.0, max_iter=500).fit(xh, yh2)
        ph = meta.predict_proba(xh)[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip", y_min=cv.EPS, y_max=1 - cv.EPS).fit(ph, yh2)
        xt = np.column_stack([logit(test[m].loc[idx, "raw"].to_numpy()) for m in sb])
        w["stack"] = iso.predict(meta.predict_proba(xt)[:, 1])
        y = w["y"].to_numpy()
        blocks = cv.block_ids(pd.Series(idx.get_level_values("date")))
        ref = w["climatology"].to_numpy()
        lgb_loss = (np.clip(w["lightgbm"], cv.EPS, 1 - cv.EPS).to_numpy() - y) ** 2
        for m in [c for c in w.columns if c != "y"]:
            p = np.clip(w[m].to_numpy(), cv.EPS, 1 - cv.EPS)
            s = cv.score(y, p, ref)
            loss = (p - y) ** 2
            g, glo, ghi = cv.block_bootstrap(blocks, loss, (ref - y) ** 2, draws=500)
            d, dlo, dhi = cv.block_bootstrap(blocks, loss, lgb_loss, draws=500)
            rows.append({"h": h, "model": m, "n": s["n"], "brier": s["brier"], "bss": s["bss"], "auc": s["auc"], "ece": s["ece"],
                         "gain_vs_clim": g, "gain_vs_clim_lo": glo, "gain_vs_clim_hi": ghi,
                         "gain_vs_lgbm": d, "gain_vs_lgbm_lo": dlo, "gain_vs_lgbm_hi": dhi})
        wide_all.append(w.reset_index().assign(h=h))
        print("scored h", h, flush=True)
    sc = pd.DataFrame(rows)
    sc.to_csv(RES / "live_scores.csv", index=False)
    pd.concat(wide_all).to_parquet(RES / "live_test_preds.parquet", index=False)
    keep = ["h", "model", "n", "brier", "bss", "auc", "ece", "gain_vs_lgbm", "gain_vs_lgbm_lo", "gain_vs_lgbm_hi"]
    stack = {}
    for h, g in pd.concat(wide_all).groupby("h"):
        y, p = g["y"].to_numpy(), g["stack"].to_numpy()
        b = np.minimum((p * 10).astype(int), 9)
        stack[int(h)] = [{"n": int((b == i).sum()), "wet": round(float(y[b == i].mean()), 4) if (b == i).any() else None}
                         for i in range(10)]
    (ROOT / "site" / "data" / "live_scores.json").write_text(json.dumps(
        {"rows": json.loads(sc[keep].round(6).to_json(orient="records")), "stack_reliability": stack}))

    # what live-only inputs cost at horizon 1: same rows, Phase 5 models
    p5 = pd.read_parquet(RES / "test_preds.parquet")
    w1 = pd.concat(wide_all)
    w1 = w1[w1.h == 1].merge(p5[["station", "date", "lightgbm_cal", "stack_cal"]], on=["station", "date"], how="inner") if "lightgbm_cal" in p5 else None
    if w1 is not None and len(w1):
        y = w1["y"].to_numpy()
        for a, b in (("lightgbm", "lightgbm_cal"), ("stack", "stack_cal")):
            print(f"h1 same {len(w1)} rows: live {a} {np.mean((w1[a] - y) ** 2):.4f} vs full-benchmark {np.mean((w1[b] - y) ** 2):.4f}")
    print(sc.pivot(index="model", columns="h", values="brier").round(4).sort_values(1 if 1 in sc.h.values else sc.h.min()).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
