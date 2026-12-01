"""Stage 40 (Phase 7, E10): calibration and uncertainty on the frozen test predictions.

Recalibrators (none, Platt, temperature scaling, isotonic) are fitted on development out-of-fold
predictions only and applied to the test years. Then: reliability curves and ECE/MCE with block-
bootstrap intervals, Brier decomposition, subgroup calibration, split-conformal prediction sets
for the binary outcome (calibration data: development out-of-fold; coverage checked on test).
Outputs (reports/results): calibration_methods.csv, calibration_subgroups.csv,
conformal_coverage.csv, reliability_curves.csv; reports/figures/reliability.png
"""

from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from indiarain.config import ROOT, STATIONS
from indiarain.evaluation import cv
from indiarain.evaluation.metrics import brier_decomposition, maximum_calibration_error

OUT = ROOT / "reports" / "results"
FIG = ROOT / "reports" / "figures"
ZONE = {s.name: s.zone for s in STATIONS}
MODELS = ("lightgbm", "xgboost", "catboost", "rf", "logistic_l2", "mlp", "stack")


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def calibrators(dev_p: np.ndarray, dev_y: np.ndarray):
    platt = LogisticRegression(C=1e6).fit(logit(dev_p)[:, None], dev_y)

    def nll(tmp):
        q = np.clip(sigmoid(logit(dev_p) / tmp), 1e-6, 1 - 1e-6)
        return -np.mean(dev_y * np.log(q) + (1 - dev_y) * np.log(1 - q))

    temp = minimize_scalar(nll, bounds=(0.3, 5), method="bounded").x
    iso = IsotonicRegression(out_of_bounds="clip", y_min=cv.EPS, y_max=1 - cv.EPS).fit(dev_p, dev_y)
    return {
        "none": lambda p: np.asarray(p),
        "platt": lambda p: platt.predict_proba(logit(p)[:, None])[:, 1],
        "temperature": lambda p: sigmoid(logit(p) / temp),
        "isotonic": lambda p: iso.predict(p),
    }, temp


def conformal_sets(cal_p, cal_y, test_p, alpha):
    """Split conformal for a binary outcome. Score = 1 - probability of the true class."""
    s = np.where(cal_y == 1, 1 - cal_p, cal_p)
    n = len(s)
    q = np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher")
    in1, in0 = (1 - test_p) <= q, test_p <= q  # class 1 / class 0 in the set
    return in0, in1


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    t = pd.read_parquet(OUT / "test_preds.parquet")
    y = t["y"].to_numpy()
    blocks = cv.block_ids(t["date"])
    rows, curves, subs, conf = [], [], [], []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for name in [m for m in MODELS if m in t]:
        dev = pd.read_parquet(OUT / "dev_oof" / f"{name}.parquet").dropna(subset=["p"])
        cals, temp = calibrators(dev["p"].to_numpy(), dev["y"].to_numpy())
        for cname, fn in cals.items():
            p = np.clip(fn(t[name].to_numpy()), cv.EPS, 1 - cv.EPS)
            e = cv.ece(y, p)
            boot = []
            rng = np.random.default_rng(0)
            uniq = np.unique(blocks)
            for _ in range(200):
                pick = rng.choice(uniq, len(uniq))
                idx = np.concatenate([np.where(blocks == b)[0] for b in pick[:60]])
                boot.append(cv.ece(y[idx], p[idx]))
            dec = brier_decomposition(y, p)
            rows.append({"model": name, "calibration": cname, "temperature": temp if cname == "temperature" else np.nan,
                         "brier": float(np.mean((p - y) ** 2)), "ece": e, "ece_lo": np.percentile(boot, 2.5),
                         "ece_hi": np.percentile(boot, 97.5), "mce": maximum_calibration_error(y, p),
                         "reliability": dec[0], "resolution": dec[1], "uncertainty": dec[2]})
            if cname in ("none", "isotonic") and name in ("lightgbm", "logistic_l2"):
                bins = np.clip((p * 10).astype(int), 0, 9)
                for b in range(10):
                    m = bins == b
                    if m.sum() > 50:
                        curves.append({"model": name, "calibration": cname, "bin": b, "mean_pred": p[m].mean(),
                                       "obs_freq": y[m].mean(), "n": int(m.sum())})
        if name == "lightgbm":
            for ax, cname in zip(axes, ("none", "isotonic"), strict=True):
                p = np.clip(cals[cname](t[name].to_numpy()), cv.EPS, 1 - cv.EPS)
                c = pd.DataFrame([r for r in curves if r["model"] == name and r["calibration"] == cname])
                ax.plot([0, 1], [0, 1], "k--", lw=0.8)
                ax.plot(c["mean_pred"], c["obs_freq"], "o-")
                ax.set_title(f"LightGBM, {cname} (test 2015-2024)")
                ax.set_xlabel("forecast probability")
                ax.set_ylabel("observed frequency")
                ax.inset_axes([0.58, 0.1, 0.38, 0.22]).hist(p, bins=20, color="grey")
            # subgroup calibration of the isotonic version
            p = np.clip(cals["isotonic"](t[name].to_numpy()), cv.EPS, 1 - cv.EPS)
            month = t["date"].dt.month
            groups = {"JJAS": month.isin([6, 7, 8, 9]).to_numpy(), "other_months": ~month.isin([6, 7, 8, 9]).to_numpy()}
            for z in sorted(set(ZONE.values())):
                groups[f"zone:{z}"] = t["station"].map(ZONE).eq(z).to_numpy()
            for gname, mask in groups.items():
                subs.append({"group": gname, "n": int(mask.sum()), "mean_pred": p[mask].mean(),
                             "obs_freq": y[mask].mean(), "ece": cv.ece(y[mask], p[mask]),
                             "brier": float(np.mean((p[mask] - y[mask]) ** 2))})
            # conformal prediction (isotonic probabilities; calibration set = development OOF)
            cal_p = np.clip(cals["isotonic"](dev["p"].to_numpy()), cv.EPS, 1 - cv.EPS)
            for alpha in (0.2, 0.1, 0.05):
                in0, in1 = conformal_sets(cal_p, dev["y"].to_numpy(), p, alpha)
                covered = np.where(y == 1, in1, in0)
                size = in0.astype(int) + in1.astype(int)
                conf.append({"alpha": alpha, "target_coverage": 1 - alpha, "coverage": covered.mean(),
                             "coverage_wet_days": covered[y == 1].mean(), "coverage_dry_days": covered[y == 0].mean(),
                             "singleton": (size == 1).mean(), "both_labels": (size == 2).mean(),
                             "empty": (size == 0).mean(),
                             "coverage_JJAS": covered[groups["JJAS"]].mean(),
                             "coverage_other": covered[groups["other_months"]].mean()})
    fig.tight_layout()
    fig.savefig(FIG / "reliability.png", dpi=130)
    pd.DataFrame(rows).round(5).to_csv(OUT / "calibration_methods.csv", index=False)
    pd.DataFrame(curves).round(4).to_csv(OUT / "reliability_curves.csv", index=False)
    pd.DataFrame(subs).round(4).to_csv(OUT / "calibration_subgroups.csv", index=False)
    pd.DataFrame(conf).round(4).to_csv(OUT / "conformal_coverage.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(pd.DataFrame(conf).round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
