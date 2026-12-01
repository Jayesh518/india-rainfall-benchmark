"""Phase 4 (M0) statistical baselines for next-day rain occurrence. They use IMD rainfall only (D1).

Each function maps (history, val_mask, train_mask) of ONE station to probabilities for the
validation rows. ``h`` is that station's frame sorted by date with columns:
date, rain_mm, wet (rain >= 2.5 mm at t), y (wet at t+1). Parameters are estimated on the
training rows only; the validation rows may use rainfall up to day t (known at 08:30 IST on t).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

EPS = 1e-4
WET_MM = 2.5


def _harmonics(dates: pd.Series, k: int = 2) -> np.ndarray:
    ang = 2 * np.pi * dates.dt.dayofyear.to_numpy() / 365.25
    return np.column_stack([f(j * ang) for j in range(1, k + 1) for f in (np.sin, np.cos)])


def always_dry(h: pd.DataFrame, train: np.ndarray, val: np.ndarray) -> np.ndarray:
    return np.full(val.sum(), EPS)


def persistence(h: pd.DataFrame, train: np.ndarray, val: np.ndarray) -> np.ndarray:
    return np.clip(h.loc[val, "wet"].to_numpy(dtype=float), EPS, 1 - EPS)


def climatology_doy(h: pd.DataFrame, train: np.ndarray, val: np.ndarray, half_window: int = 15) -> np.ndarray:
    tr = h[train & h["y"].notna().to_numpy()]
    doy = np.minimum(tr["date"].dt.dayofyear.to_numpy(), 365) - 1
    n = np.bincount(doy, minlength=365).astype(float)
    w = np.bincount(doy, weights=tr["y"].to_numpy(), minlength=365)
    k = 2 * half_window + 1
    pad = lambda a: np.concatenate([a[-half_window:], a, a[:half_window]])  # noqa: E731
    p = np.convolve(pad(w), np.ones(k), "valid") / np.maximum(np.convolve(pad(n), np.ones(k), "valid"), 1)
    v = np.minimum(h.loc[val, "date"].dt.dayofyear.to_numpy(), 365) - 1
    return np.clip(p[v], EPS, 1 - EPS)


def markov(h: pd.DataFrame, train: np.ndarray, val: np.ndarray, order: int = 1) -> np.ndarray:
    """Station x month transition probabilities, Laplace smoothed towards the month climatology."""
    wet = h["wet"].to_numpy()
    state = wet.astype(int) if order == 1 else wet.astype(int) + 2 * np.r_[0, wet[:-1]].astype(int)
    month = h["date"].dt.month.to_numpy() - 1
    y = h["y"].to_numpy()
    k = 2 if order == 1 else 4
    use = train & ~np.isnan(y)
    cnt = np.zeros((12, k, 2))
    np.add.at(cnt, (month[use], state[use], y[use].astype(int)), 1)
    month_rate = (cnt[:, :, 1].sum(1) + 1) / (cnt.sum((1, 2)) + 2)
    prior = 4.0
    p = (cnt[:, :, 1] + prior * month_rate[:, None]) / (cnt.sum(2) + prior)
    return np.clip(p[month[val], state[val]], EPS, 1 - EPS)


def logistic_history(h: pd.DataFrame, train: np.ndarray, val: np.ndarray) -> np.ndarray:
    """Seasonal logistic regression on the last three wet/dry days and log rain of day t."""
    from sklearn.linear_model import LogisticRegression

    wet = h["wet"].to_numpy()
    harm = _harmonics(h["date"])
    x = np.column_stack(
        [wet, np.r_[0, wet[:-1]], np.r_[0, 0, wet[:-2]], np.log1p(h["rain_mm"].to_numpy()), harm,
         harm * wet[:, None]]
    )
    y = h["y"].to_numpy()
    use = train & ~np.isnan(y)
    m = LogisticRegression(C=1.0, max_iter=300).fit(x[use], y[use])
    return np.clip(m.predict_proba(x[val])[:, 1], EPS, 1 - EPS)


def _categories(rain: np.ndarray) -> np.ndarray:
    return np.digitize(rain, [WET_MM, 15.6]).astype(int)  # dry, light, moderate+


def hmm_forward(h: pd.DataFrame, train: np.ndarray, val: np.ndarray, states: int = 3) -> np.ndarray:
    """Two categorical HMMs (JJAS, other months). Predictions use filtered (causal) state beliefs."""
    from hmmlearn.hmm import CategoricalHMM

    obs = _categories(h["rain_mm"].to_numpy())
    month = h["date"].dt.month.to_numpy()
    year = h["date"].dt.year.to_numpy()
    season = np.isin(month, [6, 7, 8, 9]).astype(int)
    out = np.full(len(h), np.nan)
    for s in (0, 1):
        # contiguous segments of the same season-year
        seg = np.cumsum(np.r_[True, (season[1:] != season[:-1]) | (year[1:] != year[:-1])])
        in_tr = train & (season == s)
        ids = list(np.unique(seg[in_tr]))
        data, lengths = [], []
        for i in ids:
            part = obs[(seg == i) & train]
            if len(part) > 10:
                data.append(part)
                lengths.append(len(part))
        if not data:
            continue
        model = CategoricalHMM(n_components=states, n_iter=40, tol=1e-3, random_state=0, n_features=3)
        model.fit(np.concatenate(data).reshape(-1, 1), lengths)
        pi, a, b = model.startprob_, model.transmat_, model.emissionprob_
        wet_given_state = b[:, 1] + b[:, 2]
        for i in np.unique(seg[season == s]):
            idx = np.where(seg == i)[0]
            alpha = None
            for j in idx:
                alpha = pi * b[:, obs[j]] if alpha is None else (alpha @ a) * b[:, obs[j]]
                alpha = alpha / alpha.sum()
                # next day can fall in the other season; use this season's chain (transition across
                # the boundary is a small edge effect, noted in the Phase 4 report)
                out[j] = float((alpha @ a) @ wet_given_state)
    return np.clip(out[val], EPS, 1 - EPS)


def sarimax(h: pd.DataFrame, train: np.ndarray, val: np.ndarray) -> np.ndarray:
    """ARIMA(2,0,1) on log1p rain with annual harmonics; Gaussian one-step-ahead predictive law.

    P(wet tomorrow) = P(log1p rain > log1p(2.5)) with a season-specific residual sd. The Gaussian
    law cannot represent a point mass at zero, which is the known weakness of this baseline.
    """
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    z = np.log1p(h["rain_mm"].to_numpy())
    harm = _harmonics(h["date"])
    end = int(np.where(train)[0].max()) + 1
    res = SARIMAX(z[:end], exog=harm[:end], order=(2, 0, 1), trend="c").fit(disp=False, maxiter=60)
    full = SARIMAX(z, exog=harm, order=(2, 0, 1), trend="c").smooth(res.params)
    pm = np.asarray(full.get_prediction(start=0, end=len(z) - 1).predicted_mean)  # one step ahead
    month = h["date"].dt.month.to_numpy()
    resid = z[:end] - pm[:end]
    sd = pd.Series(resid).groupby(month[:end]).std().reindex(range(1, 13)).fillna(resid.std()).to_numpy()
    mean_next = np.r_[pm[1:], np.nan]  # forecast of day t+1 given data to t
    sd_next = sd[np.r_[month[1:], month[-1:]] - 1]
    p = 1 - norm.cdf((np.log1p(WET_MM) - mean_next) / sd_next)
    return np.clip(p[val], EPS, 1 - EPS)


BASELINES = {
    "always_dry": always_dry,
    "persistence": persistence,
    "climatology_doy": climatology_doy,
    "markov1": lambda h, tr, va: markov(h, tr, va, 1),
    "markov2": lambda h, tr, va: markov(h, tr, va, 2),
    "logistic_history": logistic_history,
    "hmm3": hmm_forward,
    "sarimax": sarimax,
}
