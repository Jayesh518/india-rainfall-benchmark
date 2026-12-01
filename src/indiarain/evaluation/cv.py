"""Development cross-validation and pooled scoring (see conf/protocol.yaml).

Folds are expanding windows inside 2001-2014 with a 30-day purge between training and validation.
Everything model-related (tuning, calibration, thresholds, feature choice) uses these folds only;
the 2015-2024 test years are never read here.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

PURGE_DAYS = 30
DEV_FOLDS: tuple[tuple[int, int], ...] = ((2005, 2006), (2007, 2008), (2009, 2010), (2011, 2012), (2013, 2014))
DEV_END = "2014-12-31"
EPS = 1e-6


def fold_masks(dates: pd.Series, first_train: str = "2001-01-01") -> list[tuple[np.ndarray, np.ndarray]]:
    """Boolean (train, validation) masks per development fold; ``dates`` is any date column."""
    out = []
    for a, b in DEV_FOLDS:
        v0 = pd.Timestamp(f"{a}-01-01")
        val = ((dates >= v0) & (dates <= pd.Timestamp(f"{b}-12-31"))).to_numpy()
        train = ((dates >= pd.Timestamp(first_train)) & (dates < v0 - pd.Timedelta(days=PURGE_DAYS))).to_numpy()
        out.append((train, val))
    return out


def climatology(train: pd.DataFrame, target: pd.DataFrame, half_window: int = 15) -> np.ndarray:
    """Station day-of-year climatology of next-day wet probability, circularly smoothed.

    ``train``/``target`` need station, date; train also y. Returns one probability per target row.
    """
    doy = np.minimum(train["date"].dt.dayofyear.to_numpy(), 365) - 1
    tdoy = np.minimum(target["date"].dt.dayofyear.to_numpy(), 365) - 1
    out = np.full(len(target), np.nan)
    kernel = np.ones(2 * half_window + 1) / (2 * half_window + 1)
    pooled = float(train["y"].mean())
    for st, idx in target.groupby("station").indices.items():
        sub = train[train["station"].to_numpy() == st]
        if sub.empty:
            out[idx] = pooled
            continue
        n = np.bincount(doy[(train["station"].to_numpy() == st)], minlength=365).astype(float)
        w = np.bincount(doy[(train["station"].to_numpy() == st)], weights=sub["y"].to_numpy(), minlength=365)
        pad = lambda a: np.concatenate([a[-half_window:], a, a[:half_window]])  # noqa: E731
        num = np.convolve(pad(w), kernel, mode="valid") * (2 * half_window + 1)
        den = np.convolve(pad(n), kernel, mode="valid") * (2 * half_window + 1)
        out[idx] = (num / np.maximum(den, 1))[tdoy[idx]]
    return np.clip(out, EPS, 1 - EPS)


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = which == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def contingency_scores(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    f = p >= threshold
    a, b = int((y.astype(bool) & f).sum()), int((~y.astype(bool) & f).sum())
    c, d = int((y.astype(bool) & ~f).sum()), int((~y.astype(bool) & ~f).sum())
    n = a + b + c + d
    chance = ((a + c) * (a + b)) / n if n else 0.0
    exp = ((a + b) * (a + c) + (c + d) * (b + d)) / n if n else 0.0
    div = lambda x, y_: x / y_ if y_ else float("nan")  # noqa: E731
    return {
        "pod": div(a, a + c),
        "far": div(b, a + b),
        "csi": div(a, a + b + c),
        "ets": div(a - chance, a + b + c - chance),
        "hss": div(a + d - exp, n - exp),
    }


def best_hss_threshold(y: np.ndarray, p: np.ndarray) -> float:
    grid = np.linspace(0.05, 0.95, 91)
    scores = [contingency_scores(y, p, t)["hss"] for t in grid]
    return float(grid[int(np.nanargmax(scores))])


def score(y: np.ndarray, p: np.ndarray, p_ref: np.ndarray, threshold: float | None = None) -> dict[str, Any]:
    """Pooled scores of probabilities ``p`` against binary ``y``; ``p_ref`` is the reference forecast."""
    p = np.clip(p, EPS, 1 - EPS)
    brier = float(np.mean((p - y) ** 2))
    ref = float(np.mean((p_ref - y) ** 2))
    thr = best_hss_threshold(y, p) if threshold is None else threshold
    out = {
        "n": len(y),
        "brier": brier,
        "bss": 1 - brier / ref,
        "logloss": float(log_loss(y, p, labels=[0, 1])),
        "auc": float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else float("nan"),
        "ece": ece(y, p),
        "threshold": thr,
    }
    out.update(contingency_scores(y, p, thr))
    return out


def block_ids(dates: pd.Series) -> np.ndarray:
    return (dates.dt.year * 12 + dates.dt.month).to_numpy()


def block_bootstrap(
    blocks: np.ndarray,
    loss_a: np.ndarray,
    loss_ref: np.ndarray | None = None,
    draws: int = 1000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """95% interval of mean(loss_ref - loss_a) (or of mean(loss_a) when no reference), resampling
    year-month blocks. For a skill score pass loss_a = model Brier terms, loss_ref = reference."""
    uniq, inv = np.unique(blocks, return_inverse=True)
    a = np.bincount(inv, weights=loss_a)
    n = np.bincount(inv).astype(float)
    r = np.bincount(inv, weights=loss_ref) if loss_ref is not None else None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(draws, len(uniq)))
    tot = n[idx].sum(1)
    if r is None:
        stat = a[idx].sum(1) / tot
        point = a.sum() / n.sum()
    else:
        stat = (r[idx].sum(1) - a[idx].sum(1)) / tot
        point = (r.sum() - a.sum()) / n.sum()
    return float(point), float(np.percentile(stat, 2.5)), float(np.percentile(stat, 97.5))


def run_cv(
    fit_predict: Callable[[np.ndarray, np.ndarray], np.ndarray],
    dates: pd.Series,
    first_train: str = "2001-01-01",
) -> np.ndarray:
    """Out-of-fold probabilities over the development validation years.

    ``fit_predict(train_mask, val_mask)`` returns probabilities for the validation rows.
    Rows outside every validation fold get NaN.
    """
    oof = np.full(len(dates), np.nan)
    for train, val in fold_masks(dates, first_train):
        oof[val] = fit_predict(train, val)
    return oof
