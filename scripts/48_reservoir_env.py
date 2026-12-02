"""Stage 48 (Phase 11, M6-c): downstream decision value of each forecast in a reservoir environment.

A small Gym-style environment (no external dependency) per city. Storage S in 0..10 units. Each day,
before the next day's rain is known, the operator releases a in {0, 1, 2} units: the first unit is
useful (demand, +1), the second is a precautionary release (-0.2, frees capacity). Next day's inflow
is 0 on a dry day (IMD < 2.5 mm) and min(6, 1 + floor(mm / 15)) units on a wet day. Storage above 10
overflows: -5 per unit (flood damage). Reward per day = delivered - 0.2 * precautionary - 5 * overflow.

State = (storage, season, forecast bin). The forecast bin is the next-day wet probability of a
forecast model in 6 bins; "none" has one bin; "oracle" sees tomorrow's inflow class exactly.
The same agent (value iteration on the empirical MDP, gamma 0.95; model-based tabular RL) is fitted once per
forecast on the development out-of-fold years (2005-2014) and then run greedily on the test years
2015-2024. Reported: mean reward per day on test, gain over "none" and over LightGBM with a year-month
block bootstrap, and value of information (gap between oracle and no forecast).
Outputs: reports/results/reservoir_value.csv, reservoir_value_all_cities.csv
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from indiarain.config import DATA_PROCESSED, ROOT
from indiarain.evaluation import cv

OUT = ROOT / "reports" / "results"
CITIES = ["Mumbai", "Delhi", "Chennai", "Kolkata", "Bengaluru", "Guwahati"]
N, ACTIONS, GAMMA, EPOCHS = 10, 3, 0.95, 40
EDGES = np.array([0.05, 0.15, 0.30, 0.50, 0.70])
TEST_COL = {"logistic_l2": "logistic_l2_cal", "lightgbm": "lightgbm_cal", "graph": "g_graph_cal",
            "climatology": "climatology"}
MODELS = ["none", "climatology", "logistic_l2", "lightgbm", "graph", "oracle"]


def inflow(mm: np.ndarray) -> np.ndarray:
    return np.where(mm >= 2.5, np.minimum(6, 1 + np.floor(mm / 15)), 0).astype(int)


def season(dates: pd.Series) -> np.ndarray:
    m = dates.dt.month.to_numpy()
    return np.select([np.isin(m, [6, 7, 8, 9]), np.isin(m, [10, 11]), np.isin(m, [12, 1, 2])], [0, 1, 2], 3)


def step(s: int, a: int, inf: int):
    rel = min(a, s)
    after = s - rel + inf
    over = max(0, after - N)
    r = min(rel, 1) - 0.2 * max(rel - 1, 0) - 5.0 * over
    return min(N, after), r


def train_agent(bins, seas, inf, n_bins):
    """Value iteration on the empirical MDP estimated from the development years (model-based RL).

    Transition of the exogenous part (inflow, next season, next forecast bin) given (season, bin) is
    counted from the development chain, smoothed towards the season-pooled distribution; storage
    dynamics and rewards are known. Returns Q[storage, season, bin, action].
    """
    n_inf = 7
    cnt = np.zeros((4, n_bins, n_inf, 4, n_bins))
    np.add.at(cnt, (seas[:-1], bins[:-1], inf[:-1], seas[1:], bins[1:]), 1)
    pooled = cnt.sum(1, keepdims=True)
    pooled = pooled / np.maximum(pooled.sum((2, 3, 4), keepdims=True), 1)
    prob = (cnt + 2.0 * pooled) / (cnt.sum((2, 3, 4), keepdims=True) + 2.0)
    s2 = np.zeros((N + 1, ACTIONS, n_inf), int)
    rew = np.zeros((N + 1, ACTIONS, n_inf))
    for s in range(N + 1):
        for a in range(ACTIONS):
            for i in range(n_inf):
                s2[s, a, i], rew[s, a, i] = step(s, a, i)
    v = np.zeros((N + 1, 4, n_bins))
    for _ in range(400):
        ev = v[s2]  # (S, A, inf, season', bin')
        q = np.einsum("sbikc,xaikc->xasb", prob, rew[..., None, None] + GAMMA * ev)
        v_new = q.max(1)
        if np.abs(v_new - v).max() < 1e-7:
            v = v_new
            break
        v = v_new
    return np.transpose(q, (0, 2, 3, 1))


def run_greedy(q, bins, seas, inf):
    s, rewards = 5, np.zeros(len(inf) - 1)
    for t in range(len(inf) - 1):
        a = int(np.argmax(q[s, seas[t], bins[t]]))
        s, rewards[t] = step(s, a, inf[t])
    return rewards


def main() -> int:
    feat = pd.read_parquet(DATA_PROCESSED / "features_v2.parquet", columns=["station", "date", "y", "y_mm"])
    t = pd.read_parquet(OUT / "test_preds.parquet")
    g = pd.read_parquet(OUT / "test_preds_graph.parquet")[["station", "date", "g_graph_cal"]]
    t = t.merge(g, on=["station", "date"])
    dev = {}
    for m in ("logistic_l2", "lightgbm"):
        o = pd.read_parquet(OUT / "dev_oof" / f"{m}.parquet").dropna(subset=["p"])
        iso = IsotonicRegression(out_of_bounds="clip", y_min=cv.EPS, y_max=1 - cv.EPS).fit(o["p"], o["y"])
        dev[m] = o.assign(p=iso.predict(o["p"]))[["station", "date", "p"]]
    og = pd.read_parquet(OUT / "dev_oof_graph" / "graph.parquet").dropna(subset=["p"])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=cv.EPS, y_max=1 - cv.EPS).fit(og["p"], og["y"])
    dev["graph"] = og.assign(p=iso.predict(og["p"]))[["station", "date", "p"]]
    d_all = feat[feat["date"] <= cv.DEV_END].reset_index(drop=True)
    clim = np.full(len(d_all), np.nan)
    for tr, va in cv.fold_masks(d_all["date"]):
        clim[va] = cv.climatology(d_all[tr], d_all[va])
    dev["climatology"] = d_all.assign(p=clim).dropna(subset=["p"])[["station", "date", "p"]]

    rows = []
    for city in CITIES:
        dt = feat[(feat["station"] == city) & feat["y_mm"].notna()]
        dv = dt[dt["date"].isin(dev["lightgbm"].query("station == @city")["date"])].sort_values("date").reset_index(drop=True)
        te = t[t["station"] == city].sort_values("date").reset_index(drop=True)
        inf_d, inf_t = inflow(dv["y_mm"].to_numpy()), inflow(te["y_mm"].to_numpy())
        sd, st = season(dv["date"]), season(te["date"])
        res = {}
        for m in MODELS:
            if m == "none":
                bd, bt, nb = np.zeros(len(dv), int), np.zeros(len(te), int), 1
            elif m == "oracle":
                bd, bt, nb = inf_d, inf_t, 7
            else:
                pdv = dv[["station", "date"]].merge(dev[m], on=["station", "date"], how="left")["p"].to_numpy()
                bd = np.searchsorted(EDGES, pdv)
                bt = np.searchsorted(EDGES, te[TEST_COL[m]].to_numpy())
                nb = 6
            q = train_agent(bd, sd, inf_d, nb)
            res[m] = run_greedy(q, bt, st, inf_t)
            rows.append({"city": city, "forecast": m, "mean_reward_per_day": res[m].mean(),
                         "flood_free_share": np.nan})
            print(city, m, round(res[m].mean(), 4), flush=True)
        blocks = cv.block_ids(te["date"].iloc[:-1])
        for m in MODELS:
            for ref in ("none", "lightgbm"):
                gn, lo, hi = cv.block_bootstrap(blocks, -res[m], -res[ref])
                rows.append({"city": city, "forecast": m, f"gain_over_{ref}": gn, f"lo_{ref}": lo, f"hi_{ref}": hi})
    r = pd.DataFrame(rows)
    r.round(5).to_csv(OUT / "reservoir_value_all_cities.csv", index=False)
    main_tab = r[r["mean_reward_per_day"].notna()].pivot(index="forecast", columns="city", values="mean_reward_per_day")
    main_tab["mean"] = main_tab.mean(1)
    main_tab.round(4).loc[MODELS].to_csv(OUT / "reservoir_value.csv")
    print(main_tab.round(4).loc[MODELS].to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
