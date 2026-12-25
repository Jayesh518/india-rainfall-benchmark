"""Stage 64 (Phase 17): self-supervised pretraining of the Transformer encoder. POST HOC.

Pretext task: hide 30% of the days in a 30-day window and reconstruct their channels, using 2001-2014
windows and no labels. Then fine-tune for rain occurrence with all labels or a random 10% of them and
compare with the same network trained from scratch (same number of optimiser steps in every arm).
Fit 2001-2011, isotonic calibration on 2012-2014, predict 2015-2024; 3 seeds.
Writes reports/results/ssl.csv.
"""

from __future__ import annotations

import importlib.util
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.isotonic import IsotonicRegression
from torch import nn

from indiarain.config import DATA_PROCESSED, ROOT
from indiarain.evaluation import cv

warnings.filterwarnings("ignore")
spec = importlib.util.spec_from_file_location("s42", Path(__file__).with_name("42_sequence_models.py"))
s42 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s42)
OUT = ROOT / "reports" / "results"
DEV, BATCH, LR, SEEDS, MASK = s42.DEV, s42.BATCH, s42.LR, 3, 0.3
PRE_STEPS, FT_STEPS = 3000, 1400


def pretrain(x, seed):
    torch.manual_seed(seed)
    net = s42.Net("transformer", x.shape[2], 34).to(DEV)
    token = nn.Parameter(torch.zeros(s42.HIDDEN, device=DEV))
    decode = nn.Linear(s42.HIDDEN, x.shape[2]).to(DEV)
    params = [*net.proj.parameters(), net.pos, *net.core.parameters(), token, *decode.parameters()]
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=PRE_STEPS)
    for step in range(PRE_STEPS):
        xb = x[torch.randint(0, len(x), (BATCH,), device=DEV)]
        hide = torch.rand(BATCH, s42.L, device=DEV) < MASK
        h = torch.where(hide[..., None], token, net.proj(xb)) + net.pos
        loss = ((decode(net.core(h)) - xb) ** 2)[hide].mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 1000 == 0 or step == PRE_STEPS - 1:
            print(f"  pretrain seed {seed} step {step} mse {loss.item():.3f}", flush=True)
    return {k: v.detach().clone() for k, v in net.state_dict().items() if k.startswith(("proj", "pos", "core"))}


def finetune(x, st, y, idx, xs, ss, weights, seed, n_st):
    torch.manual_seed(100 + seed)
    net = s42.Net("transformer", x.shape[2], n_st).to(DEV)
    if weights is not None:
        net.load_state_dict(weights, strict=False)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=FT_STEPS)
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(FT_STEPS):
        b = idx[torch.randint(0, len(idx), (BATCH,), device=DEV)]
        opt.zero_grad()
        loss_fn(net(x[b], st[b]), y[b]).backward()
        opt.step()
        sched.step()
    net.eval()
    with torch.no_grad():
        return torch.cat([torch.sigmoid(net(xs[i:i + 4096], ss[i:i + 4096])) for i in range(0, len(xs), 4096)]).cpu().numpy()


def main() -> int:
    df = pd.read_parquet(DATA_PROCESSED / "features_v2.parquet")
    df = df[df["y"].notna()].reset_index(drop=True)
    x_all, rows = s42.build(df)
    sub = df.iloc[rows].reset_index(drop=True)
    stations = sorted(sub["station"].unique())
    sid = sub["station"].map({s: i for i, s in enumerate(stations)}).to_numpy(np.int64)
    y = sub["y"].to_numpy(np.float32)
    date = sub["date"]
    unlab = (date <= s42.TRAIN_END).to_numpy()
    fit = (date <= "2011-12-01").to_numpy()
    hold = ((date >= "2012-01-01") & (date <= s42.TRAIN_END)).to_numpy()
    test = ((date >= "2015-01-01") & (date <= "2024-12-31")).to_numpy()
    mu, sd = x_all[fit].mean((0, 1)), x_all[fit].std((0, 1)) + 1e-6
    x = torch.tensor((x_all - mu) / sd, device=DEV)
    st, yt = torch.tensor(sid, device=DEV), torch.tensor(y, device=DEV)
    ev = np.where(hold | test)[0]
    ev_t = torch.tensor(ev, device=DEV)
    xs, ss = x[ev_t], st[ev_t]
    is_test = test[ev]
    probs = {}
    weights = []
    for seed in range(SEEDS):
        weights.append(pretrain(x[torch.tensor(np.where(unlab)[0], device=DEV)], seed))
    for frac in (1.0, 0.1):
        for seed in range(SEEDS):
            pool = np.where(fit)[0]
            if frac < 1:
                pool = np.random.default_rng(seed).choice(pool, int(frac * len(pool)), replace=False)
            idx = torch.tensor(pool, device=DEV)
            for init, w in (("scratch", None), ("pretrained", weights[seed])):
                t0 = time.time()
                p = finetune(x, st, yt, idx, xs, ss, w, seed, len(stations))
                probs.setdefault((frac, init), []).append(p)
                print(f"frac {frac} seed {seed} {init} {time.time() - t0:.0f}s", flush=True)
    y_hold, y_test = y[ev][~is_test], y[ev][is_test]
    blocks = cv.block_ids(date.iloc[ev[is_test]].reset_index(drop=True))
    out, loss = [], {}
    for (frac, init), runs in probs.items():
        p = np.mean(runs, axis=0)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=cv.EPS, y_max=1 - cv.EPS).fit(p[~is_test], y_hold)
        q = iso.predict(p[is_test])
        loss[(frac, init)] = (q - y_test) ** 2
        out.append({"labels": frac, "init": init, "n": len(q), "brier": loss[(frac, init)].mean(), "ece": cv.ece(y_test, q)})
    for row in out:
        g, lo, hi = cv.block_bootstrap(blocks, loss[(row["labels"], row["init"])], loss[(row["labels"], "scratch")])
        row.update(gain_over_scratch=g, lo=lo, hi=hi)
    r = pd.DataFrame(out).round(6)
    r.to_csv(OUT / "ssl.csv", index=False)
    print(r.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
