"""Stage 63 (Phase 17): DQN, PPO and discrete CQL on the reservoir environment. POST HOC.

Same environment, cities and forecasts as stage 48. One agent per (algorithm, forecast, seed), shared
across the six cities (city one-hot in the state). State: storage, season, city, forecast probability.
Trained on the development years only (DQN and PPO online in the simulator, CQL from a fixed log of a
uniform random policy), then run greedily on 2015-2024. Settings are constants below, not tuned.
Sequential reservoir control only: model selection and alerts have no state transitions, so they stay
bandit problems (stage 47). Writes reports/results/deep_rl.csv and deep_rl_by_city.csv.
"""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.isotonic import IsotonicRegression
from torch import nn

from indiarain.config import DATA_PROCESSED, ROOT
from indiarain.evaluation import cv

spec = importlib.util.spec_from_file_location("r48", Path(__file__).with_name("48_reservoir_env.py"))
env = importlib.util.module_from_spec(spec)
spec.loader.exec_module(env)
OUT = ROOT / "reports" / "results"
FORECASTS = ["none", "logistic_l2", "lightgbm"]
SEEDS, GAMMA = 3, env.GAMMA
NC = len(env.CITIES)
S2 = torch.zeros((env.N + 1, env.ACTIONS, 7), dtype=torch.long)
RW = torch.zeros((env.N + 1, env.ACTIONS, 7))
for _s in range(env.N + 1):
    for _a in range(env.ACTIONS):
        for _i in range(7):
            S2[_s, _a, _i], RW[_s, _a, _i] = env.step(_s, _a, _i)


def chains():
    feat = pd.read_parquet(DATA_PROCESSED / "features_v2.parquet", columns=["station", "date", "y", "y_mm"])
    t = pd.read_parquet(OUT / "test_preds.parquet")
    dev_p = {}
    for m in FORECASTS[1:]:
        o = pd.read_parquet(OUT / "dev_oof" / f"{m}.parquet").dropna(subset=["p"])
        iso = IsotonicRegression(out_of_bounds="clip", y_min=cv.EPS, y_max=1 - cv.EPS).fit(o["p"], o["y"])
        dev_p[m] = o.assign(**{m: iso.predict(o["p"])})[["station", "date", m]]
    dev, test = [], []
    for city in env.CITIES:
        dt = feat[(feat["station"] == city) & feat["y_mm"].notna()]
        for d in dev_p.values():
            dt_m = d[d.station == city]
            dt = dt.merge(dt_m, on=["station", "date"], how="left")
        dv = dt.dropna(subset=FORECASTS[1:]).sort_values("date").reset_index(drop=True)
        dev.append(dv[dv["date"] <= cv.DEV_END])
        te = t[t["station"] == city].sort_values("date").reset_index(drop=True)
        test.append(te.assign(**{m: te[env.TEST_COL[m]] for m in FORECASTS[1:]}))
    return dev, test


def exo(frames, forecast):
    """Exogenous features (season, city, forecast), inflow class, and each chain's start and length."""
    xs, infs, starts, lens = [], [], [], []
    n = 0
    for c, d in enumerate(frames):
        season = np.eye(4)[env.season(d["date"])]
        city = np.tile(np.eye(NC)[c], (len(d), 1))
        p = d[forecast].to_numpy() if forecast != "none" else np.zeros(len(d))
        xs.append(np.column_stack([season, city, p, np.sqrt(p)]))
        infs.append(env.inflow(d["y_mm"].to_numpy()))
        starts.append(n)
        lens.append(len(d))
        n += len(d)
    return torch.tensor(np.concatenate(xs), dtype=torch.float32), torch.tensor(np.concatenate(infs)), starts, lens


def state(s, x):
    f = s.float() / env.N
    return torch.cat([f[:, None], (f * f)[:, None], x], 1)


class Vec:
    """Many parallel reservoirs walking the development chains."""

    def __init__(self, x, inf, starts, lens, n, gen):
        self.x, self.inf, self.gen, self.n = x, inf, gen, n
        c = torch.randint(0, NC, (n,), generator=gen)
        self.start, self.len = torch.tensor(starts)[c], torch.tensor(lens)[c]
        self.k = (torch.rand(n, generator=gen) * self.len).long()
        self.s = torch.randint(0, env.N + 1, (n,), generator=gen)

    def obs(self):
        return state(self.s, self.x[self.start + self.k])

    def step(self, a):
        i = self.inf[self.start + self.k]
        r = RW[self.s, a, i]
        self.s = S2[self.s, a, i]
        self.k = (self.k + 1) % self.len
        return r, self.obs()


def mlp(n_in, n_out):
    return nn.Sequential(nn.Linear(n_in, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, n_out))


def fit_q(x, inf, starts, lens, gen, offline):
    """Double DQN; with offline=True a fixed random-policy log plus the CQL(H) penalty."""
    v = Vec(x, inf, starts, lens, 256, gen)
    n_in = v.obs().shape[1]
    q, qt = mlp(n_in, env.ACTIONS), mlp(n_in, env.ACTIONS)
    qt.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=1e-3)
    cap = 400_000
    bo, bn, ba, br = torch.zeros(cap, n_in), torch.zeros(cap, n_in), torch.zeros(cap, dtype=torch.long), torch.zeros(cap)
    size, head = 0, 0

    def push(o, a, r, o2):
        nonlocal size, head
        j = (torch.arange(len(a)) + head) % cap
        bo[j], ba[j], br[j], bn[j] = o, a, r, o2
        head = (head + len(a)) % cap
        size = min(cap, size + len(a))

    o = v.obs()
    if offline:
        for _ in range(cap // 256):
            a = torch.randint(0, env.ACTIONS, (256,), generator=gen)
            r, o2 = v.step(a)
            push(o, a, r, o2)
            o = o2
    steps = 6000
    for t in range(steps):
        if not offline:
            eps = max(0.05, 1 - t / (0.4 * steps))
            with torch.no_grad():
                a = q(o).argmax(1)
            rnd = torch.rand(256, generator=gen) < eps
            a[rnd] = torch.randint(0, env.ACTIONS, (int(rnd.sum()),), generator=gen)
            r, o2 = v.step(a)
            push(o, a, r, o2)
            o = o2
        j = torch.randint(0, size, (256,), generator=gen)
        with torch.no_grad():
            best = q(bn[j]).argmax(1, keepdim=True)
            target = br[j] + GAMMA * qt(bn[j]).gather(1, best)[:, 0]
        out = q(bo[j])
        taken = out.gather(1, ba[j][:, None])[:, 0]
        loss = nn.functional.smooth_l1_loss(taken, target)
        if offline:
            loss = loss + 0.2 * (torch.logsumexp(out, 1) - taken).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if t % 200 == 0:
            qt.load_state_dict(q.state_dict())
    return q


def fit_ppo(x, inf, starts, lens, gen):
    v = Vec(x, inf, starts, lens, 256, gen)
    n_in = v.obs().shape[1]
    pi, vf = mlp(n_in, env.ACTIONS), mlp(n_in, 1)
    opt = torch.optim.Adam([*pi.parameters(), *vf.parameters()], lr=1e-3)
    o, horizon = v.obs(), 64
    for _ in range(120):
        obs, acts, rews, logps, vals = [], [], [], [], []
        with torch.no_grad():
            for _t in range(horizon):
                lp = torch.log_softmax(pi(o), 1)
                a = torch.multinomial(lp.exp(), 1, generator=gen)[:, 0]
                obs.append(o)
                acts.append(a)
                logps.append(lp.gather(1, a[:, None])[:, 0])
                vals.append(vf(o)[:, 0])
                r, o = v.step(a)
                rews.append(r)
            last = vf(o)[:, 0]
        adv, run = [None] * horizon, torch.zeros(256)
        for t in reversed(range(horizon)):
            nxt = last if t == horizon - 1 else vals[t + 1]
            run = rews[t] + GAMMA * nxt - vals[t] + GAMMA * 0.95 * run
            adv[t] = run
        ob, ac, lp0, ad = torch.cat(obs), torch.cat(acts), torch.cat(logps), torch.cat(adv)
        ret = ad + torch.cat(vals)
        ad = (ad - ad.mean()) / (ad.std() + 1e-6)
        for _e in range(4):
            for j in torch.randperm(len(ac), generator=gen).split(2048):
                lp = torch.log_softmax(pi(ob[j]), 1)
                ratio = (lp.gather(1, ac[j][:, None])[:, 0] - lp0[j]).exp()
                lpi = -torch.min(ratio * ad[j], ratio.clamp(0.8, 1.2) * ad[j]).mean()
                lv = (vf(ob[j])[:, 0] - ret[j]).pow(2).mean()
                ent = -(lp.exp() * lp).sum(1).mean()
                loss = lpi + 0.5 * lv - 0.01 * ent
                opt.zero_grad()
                loss.backward()
                opt.step()
    return pi


def greedy(net, x, inf, starts, lens):
    out = []
    with torch.no_grad():
        for c in range(NC):
            s, rew = torch.tensor([5]), np.zeros(lens[c] - 1)
            for t in range(lens[c] - 1):
                k = starts[c] + t
                a = net(state(s, x[k : k + 1])).argmax(1)
                i = inf[k : k + 1]
                rew[t] = RW[s, a, i].item()
                s = S2[s, a, i]
            out.append(rew)
    return out


def main() -> int:
    torch.set_num_threads(4)
    dev, test = chains()
    tab = pd.read_csv(OUT / "reservoir_value_all_cities.csv")
    ref = tab[(tab.forecast == "lightgbm") & tab.mean_reward_per_day.notna()].set_index("city")["mean_reward_per_day"]
    daily, rows, by_city = {}, [], []
    for forecast in FORECASTS:
        tr, te = exo(dev, forecast), exo(test, forecast)
        for algo in ("dqn", "ppo", "cql"):
            t0, runs = time.time(), []
            for seed in range(SEEDS):
                torch.manual_seed(seed)
                gen = torch.Generator().manual_seed(seed)
                net = fit_ppo(*tr, gen) if algo == "ppo" else fit_q(*tr, gen, offline=algo == "cql")
                runs.append(greedy(net, *te))
            per_city = [np.mean([r[c] for r in runs], axis=0) for c in range(NC)]
            daily[(algo, forecast)] = per_city
            seed_means = [np.mean([x.mean() for x in r]) for r in runs]
            rows.append({"agent": algo, "forecast": forecast, "mean_reward_per_day": np.mean([x.mean() for x in per_city]),
                         "seed_min": min(seed_means), "seed_max": max(seed_means), "seconds": round(time.time() - t0)})
            by_city += [{"agent": algo, "forecast": forecast, "city": city, "mean_reward_per_day": per_city[c].mean(),
                         "tabular_lightgbm": ref[city]} for c, city in enumerate(env.CITIES)]
            print(rows[-1], flush=True)
            pd.DataFrame(rows).round(5).to_csv(OUT / "deep_rl.csv", index=False)
    pd.DataFrame(by_city).round(5).to_csv(OUT / "deep_rl_by_city.csv", index=False)
    print("tabular lightgbm mean", round(ref.mean(), 4))
    return 0


if __name__ == "__main__":
    sys.exit(main())
