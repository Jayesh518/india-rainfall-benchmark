"""Stage 47 (Phase 11, M6-a and M6-b): bandit policies learned on development, evaluated once on test.

M6-a adaptive ensemble selection. Arms are 8 calibrated models; context = season, zone, mean and
spread of the arms' probabilities and each arm's rolling 30-day Brier at that station (outcomes up
to the previous day only). Reward = -Brier of the chosen arm. LinUCB is trained on the development
out-of-fold stream (bandit feedback: only the chosen arm's reward is seen), then run greedily on
the test years without updating. Compared with the best single model, the static vote, the stack
and the per-row oracle (upper bound). An offline full-information ridge policy is also reported.

M6-b cost-sensitive alert policy. Actions: alert / stay silent. A missed wet day costs r, a false
alarm costs 1, r in (1, 5, 20). LinUCB on context (logit p, season, zone) is trained on the
development stream and compared on test with the dev-optimal fixed threshold, the Bayes threshold
1/(1+r), always alert and never alert.

Development probabilities are the development out-of-fold forecasts passed through isotonic
regression fitted on those same forecasts (the same map as in the frozen fit). No test row is used
for training or selection. Outputs (reports/results): rl_ensemble.csv, rl_alert.csv
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from indiarain.config import ROOT, STATIONS
from indiarain.evaluation import cv

OUT = ROOT / "reports" / "results"
ARMS = ["lightgbm", "xgboost", "catboost", "hist_gb", "mlp", "rf", "extra_trees", "logistic_l2"]
ZONES = sorted({s.zone for s in STATIONS})
ZONE = {s.name: s.zone for s in STATIONS}


def load():
    t = pd.read_parquet(OUT / "test_preds.parquet")
    dev = None
    for a in ARMS:
        o = pd.read_parquet(OUT / "dev_oof" / f"{a}.parquet").dropna(subset=["p"])
        iso = IsotonicRegression(out_of_bounds="clip", y_min=cv.EPS, y_max=1 - cv.EPS).fit(o["p"], o["y"])
        o = o.assign(**{a: iso.predict(o["p"])}).drop(columns="p")
        dev = o if dev is None else dev.merge(o.drop(columns="y"), on=["station", "date"])
    dev = dev.sort_values(["date", "station"]).reset_index(drop=True)
    te = t[["station", "date", "y", "y_mm"] + [a + "_cal" for a in ARMS] + ["stack_cal"]].copy()
    te.columns = [c[:-4] if c.endswith("_cal") else c for c in te.columns]
    return dev, te.sort_values(["date", "station"]).reset_index(drop=True)


def rolling_brier(df: pd.DataFrame) -> np.ndarray:
    """(n, n_arms) mean Brier over the 30 previous rows of the same station (strictly before)."""
    out = np.zeros((len(df), len(ARMS)))
    for i, a in enumerate(ARMS):
        e = ((df[a] - df["y"]) ** 2).groupby(df["station"])
        out[:, i] = e.transform(lambda s: s.shift(1).rolling(30, min_periods=5).mean()).fillna(0.1).to_numpy()
    return out


def context(df: pd.DataFrame, with_rolling: bool) -> np.ndarray:
    pm = df[ARMS].to_numpy()
    doy = df["date"].dt.dayofyear.to_numpy()
    zone = np.stack([(df["station"].map(ZONE) == z).to_numpy() for z in ZONES], 1).astype(float)
    cols = [np.ones(len(df)), np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
            pm.mean(1), pm.std(1) * 10, pm.mean(1) * pm.std(1) * 10]
    x = np.column_stack([*cols, zone])
    if with_rolling:
        x = np.column_stack([x, (rolling_brier(df) - 0.1) * 10])
    return x


class LinUCB:
    def __init__(self, n_arms: int, dim: int, alpha: float = 0.1, lam: float = 5.0):
        self.ainv = np.stack([np.eye(dim) / lam for _ in range(n_arms)])
        self.b = np.zeros((n_arms, dim))
        self.alpha = alpha

    def scores(self, x, explore=True):
        theta = np.einsum("aij,aj->ai", self.ainv, self.b)
        mean = theta @ x
        if not explore:
            return mean
        bonus = self.alpha * np.sqrt(np.einsum("i,aij,j->a", x, self.ainv, x))
        return mean + bonus

    def update(self, a, x, r):
        ai = self.ainv[a]
        v = ai @ x
        self.ainv[a] = ai - np.outer(v, v) / (1 + x @ v)
        self.b[a] += r * x


def ensemble_selection(dev, te):
    xd, xt = context(dev, True), context(te, True)
    pd_, pt = dev[ARMS].to_numpy(), te[ARMS].to_numpy()
    yd, yt = dev["y"].to_numpy(), te["y"].to_numpy()
    rd = -((pd_ - yd[:, None]) ** 2)
    bandit = LinUCB(len(ARMS), xd.shape[1])
    rng = np.random.default_rng(0)
    for i in rng.permutation(len(dev)):  # shuffled stream: bandit sees only the chosen arm's reward
        a = int(np.argmax(bandit.scores(xd[i])))
        bandit.update(a, xd[i], rd[i, a])
    choice = np.array([int(np.argmax(bandit.scores(x, explore=False))) for x in xt])
    # offline full-information ridge policy: one regression of each arm's reward on the context
    th = np.stack([np.linalg.solve(xd.T @ xd + 5 * np.eye(xd.shape[1]), xd.T @ rd[:, a]) for a in range(len(ARMS))])
    choice_off = np.argmax(xt @ th.T, 1)
    brier_arms = (pt - yt[:, None]) ** 2
    losses = {
        "best_single(lightgbm)": brier_arms[:, 0],
        "soft_vote(8 arms)": (pt.mean(1) - yt) ** 2,
        "stack": (te["stack"].to_numpy() - yt) ** 2,
        "linucb_bandit": brier_arms[np.arange(len(te)), choice],
        "offline_ridge_policy": brier_arms[np.arange(len(te)), choice_off],
        "oracle_per_row": brier_arms.min(1),
    }
    blocks = cv.block_ids(te["date"])
    rows = []
    for k, v in losses.items():
        g, lo, hi = cv.block_bootstrap(blocks, v, losses["best_single(lightgbm)"])
        rows.append({"policy": k, "brier": float(v.mean()), "gain_over_lightgbm": g, "lo": lo, "hi": hi})
    share = np.bincount(choice, minlength=len(ARMS)) / len(choice)
    for a, s in zip(ARMS, share, strict=True):
        rows.append({"policy": f"linucb_share_{a}", "share": s})
    r = pd.DataFrame(rows).round(5)
    r.to_csv(OUT / "rl_ensemble.csv", index=False)
    print(r.to_string(index=False))


def alert_policy(dev, te):
    def ctx(df):
        p = np.clip(df["lightgbm"].to_numpy(), 1e-3, 1 - 1e-3)
        doy = df["date"].dt.dayofyear.to_numpy()
        zone = np.stack([(df["station"].map(ZONE) == z).to_numpy() for z in ZONES], 1).astype(float)
        return np.column_stack([np.ones(len(df)), np.log(p / (1 - p)), p, np.sin(2 * np.pi * doy / 365.25),
                                np.cos(2 * np.pi * doy / 365.25), zone])

    xd, xt = ctx(dev), ctx(te)
    yd, yt = dev["y"].to_numpy(), te["y"].to_numpy()
    pd_, pt = dev["lightgbm"].to_numpy(), te["lightgbm"].to_numpy()
    blocks = cv.block_ids(te["date"])
    rows = []
    for r in (1, 5, 20):
        def cost(alert, y, r=r):
            return np.where(alert, (1 - y) * 1.0, y * float(r))  # alert & dry: false alarm 1; silent & wet: miss r

        grid = np.linspace(0.02, 0.98, 97)
        thr = grid[np.argmin([cost(pd_ >= g, yd).mean() for g in grid])]
        bandit = LinUCB(2, xd.shape[1], alpha=0.05)
        rng = np.random.default_rng(0)
        for i in rng.permutation(len(dev)):
            a = int(np.argmax(bandit.scores(xd[i])))  # 1 = alert
            bandit.update(a, xd[i], -float(cost(np.bool_(a == 1), yd[i])) / r)  # reward scaled by the cost ratio
        act = np.array([int(np.argmax(bandit.scores(x, explore=False))) for x in xt]).astype(bool)
        pol = {"fixed_dev_threshold": pt >= thr, "bayes_threshold": pt >= 1 / (1 + r), "linucb_alert": act,
               "always_alert": np.ones(len(te), bool), "never_alert": np.zeros(len(te), bool)}
        base = cost(pol["fixed_dev_threshold"], yt)
        for k, a in pol.items():
            c = cost(a, yt)
            g, lo, hi = cv.block_bootstrap(blocks, c, base)
            rows.append({"miss_to_false_alarm_cost": r, "policy": k, "mean_cost": float(c.mean()),
                         "alert_rate": float(a.mean()), "gain_over_fixed": g, "lo": lo, "hi": hi,
                         "dev_threshold": thr if k == "fixed_dev_threshold" else np.nan})
    r_ = pd.DataFrame(rows).round(5)
    r_.to_csv(OUT / "rl_alert.csv", index=False)
    print(r_.to_string(index=False))


def main() -> int:
    dev, te = load()
    print(dev.shape, te.shape, flush=True)
    ensemble_selection(dev, te)
    alert_policy(dev, te)
    return 0


if __name__ == "__main__":
    sys.exit(main())
