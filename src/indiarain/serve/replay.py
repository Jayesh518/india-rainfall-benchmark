"""Replay service over the frozen test-year forecasts (2015-2024).

There is no live feature feed, so the service replays what the frozen models predicted for a
station-day: calibrated probabilities per model, the soft-vote consensus, the disagreement
(spread across models), a split-conformal prediction set (calibrated on development out-of-fold
forecasts only), a cost-sensitive alert at the Bayes threshold, and the observed outcome.
Nothing is trained in the request path.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from indiarain.config import ROOT, STATIONS

RESULTS = ROOT / "reports" / "results"
MODELS = ["lightgbm", "xgboost", "catboost", "hist_gb", "mlp", "rf", "extra_trees", "logistic_l2", "stack"]
REFERENCE = ["markov1", "climatology_doy"]
ZONE = {s.name: s.zone for s in STATIONS}
EPS = 1e-4


@lru_cache(maxsize=1)
def _frame() -> pd.DataFrame:
    t = pd.read_parquet(RESULTS / "test_preds.parquet")
    keep = ["station", "date", "y", "y_mm", "climatology"] + [m + "_cal" for m in MODELS if m + "_cal" in t]
    keep += [c for c in ("markov1",) if c in t]
    return t[keep].set_index(["station", "date"]).sort_index()


@lru_cache(maxsize=3)
def conformal_quantile(alpha: float) -> float:
    """Split conformal threshold on the score 1 - p(true class), from development OOF LightGBM."""
    o = pd.read_parquet(RESULTS / "dev_oof" / "lightgbm.parquet").dropna(subset=["p"])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=EPS, y_max=1 - EPS).fit(o["p"], o["y"])
    p, y = iso.predict(o["p"]), o["y"].to_numpy()
    s = np.where(y == 1, 1 - p, p)
    n = len(s)
    return float(np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher"))


def stations() -> list[str]:
    return sorted(_frame().index.get_level_values("station").unique())


def date_range(station: str) -> tuple[str, str]:
    d = _frame().loc[station].index
    return str(d.min().date()), str(d.max().date())


def forecast(station: str, date: str, miss_cost: float = 5.0, alpha: float = 0.1) -> dict:
    row = _frame().loc[(station, pd.Timestamp(date))]
    probs = {m: float(row[m + "_cal"]) for m in MODELS if m + "_cal" in row}
    members = [v for k, v in probs.items() if k != "stack"]
    mean, spread = float(np.mean(members)), float(np.std(members))
    q = conformal_quantile(alpha)
    in_wet, in_dry = (1 - probs["lightgbm"]) <= q, probs["lightgbm"] <= q
    label_set = [lbl for lbl, ok in (("dry", in_dry), ("wet", in_wet)) if ok]
    thr = 1 / (1 + miss_cost)
    return {
        "station": station, "zone": ZONE.get(station), "issue_date": date,
        "target": "IMD rain >= 2.5 mm on the following day (08:30 IST to 08:30 IST)",
        "probabilities": probs,
        "reference": {"climatology": float(row["climatology"]), **({"markov1": float(row["markov1"])} if "markov1" in row else {})},
        "consensus": mean, "disagreement": spread,
        "confidence": "models disagree: low confidence" if spread > 0.1 else "models agree",
        "conformal": {"alpha": alpha, "set": label_set or ["empty"], "commits": len(label_set) == 1},
        "alert": {"miss_to_false_alarm_cost": miss_cost, "threshold": thr, "issue_warning": bool(probs["stack"] >= thr)},
        "observed": {"wet": bool(row["y"]), "rain_mm": float(row["y_mm"])},
    }


def leaderboard() -> list[dict]:
    t = pd.read_csv(RESULTS / "test_main.csv")
    t = t[t["calibrated"] == True]  # noqa: E712
    return t.sort_values("brier")[["model", "brier", "bss_vs_clim", "auc", "ece"]].round(5).to_dict("records")
