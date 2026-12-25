"""Stage 58 (Phase 16): GRU and Transformer on 30 daily ERA5-window steps, one network, five horizons.

Same protocol as stage 57 (holdout fit < 2011-12-01, isotonic on 2012-2014, refit on development
rows, test 2015-2024 once, 3 seeds). Output reports/results/live_preds/h{h}_{gru,transformer}.parquet.
"""

from __future__ import annotations

import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.isotonic import IsotonicRegression
from torch import nn

from indiarain.config import DATA_PROCESSED, ROOT
from indiarain.evaluation import cv
from indiarain.live import features as lf

warnings.filterwarnings("ignore")
OUT = ROOT / "reports" / "results" / "live_preds"
L, EPOCHS, BATCH, LR, HIDDEN, SEEDS = 30, 12, 1024, 2e-3, 64, 3
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CH = ["e_rain_sum", "e_rain_hours", "e_rain_max1h", "e_T_mean", "e_T_max", "e_T_min", "e_RH_mean", "e_TD_mean",
      "e_MSL_mean", "e_PS_mean", "e_CLD_mean", "e_WS_mean", "e_WS_max", "e_SW_mean", "e_VPD_mean", "e_P_change24",
      "c_doy_sin", "c_doy_cos"]
STATIC = [f"c_normal_h{h}" for h in lf.HORIZONS]
TRAIN_END, HOLD_FIT_END, HOLD_START = pd.Timestamp("2014-12-01"), pd.Timestamp("2011-12-01"), pd.Timestamp("2012-01-01")
TEST_START, TEST_END = pd.Timestamp("2015-01-01"), pd.Timestamp("2024-12-31")


class Net(nn.Module):
    def __init__(self, kind, n_ch, n_st):
        super().__init__()
        self.kind = kind
        self.emb = nn.Embedding(n_st, 8)
        if kind == "gru":
            self.core = nn.GRU(n_ch, HIDDEN, batch_first=True)
        else:
            self.proj = nn.Linear(n_ch, HIDDEN)
            self.pos = nn.Parameter(torch.zeros(1, L, HIDDEN))
            self.core = nn.TransformerEncoder(nn.TransformerEncoderLayer(HIDDEN, 4, 128, 0.1, batch_first=True), num_layers=2)
        self.head = nn.Sequential(nn.Linear(HIDDEN + 8 + 5, 48), nn.GELU(), nn.Dropout(0.1), nn.Linear(48, 5))

    def forward(self, x, s, z):
        h = self.core(x)[0][:, -1] if self.kind == "gru" else self.core(self.proj(x) + self.pos)[:, -1]
        return self.head(torch.cat([h, self.emb(s), z], 1))


def windows(df):
    x = df[CH].to_numpy(np.float32).copy()
    x[:, 0] = np.log1p(np.maximum(x[:, 0], 0))
    x = np.nan_to_num(x)
    st = df["station"].to_numpy()
    xs, rows = [], []
    for s in np.unique(st):
        idx = np.where(st == s)[0]
        xs.append(np.lib.stride_tricks.sliding_window_view(x[idx], (L, x.shape[1]))[:, 0])
        rows.append(idx[L - 1:])
    return np.concatenate(xs), np.concatenate(rows)


def frame(sub, mask, ok, y, p, iso, split):
    return pd.DataFrame({"split": split, "station": sub.loc[mask, "station"].to_numpy()[ok],
                         "date": sub.loc[mask, "date"].to_numpy()[ok], "y": y[ok], "raw": p, "cal": iso.predict(p)})


def train_predict(kind, tr, te, xw, sid, zs, yy, seed, n_st):
    torch.manual_seed(seed)
    mu, sd = xw[tr].mean((0, 1)), xw[tr].std((0, 1)) + 1e-6
    xt, xe = torch.tensor((xw[tr] - mu) / sd, device=DEV), torch.tensor((xw[te] - mu) / sd, device=DEV)
    st_t, st_e = torch.tensor(sid[tr], device=DEV), torch.tensor(sid[te], device=DEV)
    zt, ze = torch.tensor(zs[tr], device=DEV), torch.tensor(zs[te], device=DEV)
    yt = torch.tensor(np.nan_to_num(yy[tr]), dtype=torch.float32, device=DEV)
    mt = torch.tensor(~np.isnan(yy[tr]), dtype=torch.float32, device=DEV)
    net = Net(kind, xw.shape[2], n_st).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * ((len(xt) + BATCH - 1) // BATCH))
    bce = nn.BCEWithLogitsLoss(reduction="none")
    for _ in range(EPOCHS):
        net.train()
        perm = torch.randperm(len(xt), device=DEV)
        for i in range(0, len(xt), BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad()
            ((bce(net(xt[b], st_t[b], zt[b]), yt[b]) * mt[b]).sum() / mt[b].sum()).backward()
            opt.step()
            sched.step()
    net.eval()
    with torch.no_grad():
        return torch.cat([torch.sigmoid(net(xe[i:i + 4096], st_e[i:i + 4096], ze[i:i + 4096])) for i in range(0, len(xe), 4096)]).cpu().numpy()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(DATA_PROCESSED / "live_features.parquet").sort_values(["station", "date"]).reset_index(drop=True)
    xw, rows = windows(df)
    sub = df.iloc[rows].reset_index(drop=True)
    sid = sub["c_station"].to_numpy().astype(np.int64)
    zs = sub[STATIC].to_numpy(np.float32)
    yy = sub[[f"y{h}" for h in lf.HORIZONS]].to_numpy(np.float32)
    dates = sub["date"]
    fit_a = (dates < HOLD_FIT_END).to_numpy()
    hold = ((dates >= HOLD_START) & (dates <= TRAIN_END)).to_numpy()
    dev = (dates <= TRAIN_END).to_numpy()
    test = ((dates >= TEST_START) & (dates <= TEST_END)).to_numpy()
    for kind in ("gru", "transformer"):
        if all((OUT / f"h{h}_{kind}.parquet").exists() for h in lf.HORIZONS):
            continue
        t0 = time.time()
        ph = np.mean([train_predict(kind, fit_a, hold, xw, sid, zs, yy, s, 40) for s in range(SEEDS)], axis=0)
        pt = np.mean([train_predict(kind, dev, test, xw, sid, zs, yy, s, 40) for s in range(SEEDS)], axis=0)
        for j, h in enumerate(lf.HORIZONS):
            yh, yt_ = yy[hold, j], yy[test, j]
            okh, okt = ~np.isnan(yh), ~np.isnan(yt_)
            iso = IsotonicRegression(out_of_bounds="clip", y_min=cv.EPS, y_max=1 - cv.EPS).fit(ph[okh, j], yh[okh])
            out = pd.concat([frame(sub, hold, okh, yh, ph[okh, j], iso, "hold"), frame(sub, test, okt, yt_, pt[okt, j], iso, "test")])
            out.to_parquet(OUT / f"h{h}_{kind}.parquet", index=False)
            t = out[out.split == "test"]
            print(f"h{h} {kind:11s} test brier {np.mean((t['cal'] - t['y']) ** 2):.4f}", flush=True)
        print(kind, "done", round(time.time() - t0), "s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
