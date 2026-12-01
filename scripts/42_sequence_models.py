"""Stage 42 (Phase 9, E4): sequence models on 30-day windows of daily channels.

Models: DLinear-style linear map, GRU, LSTM, TCN (dilated causal convolutions), small Transformer
encoder. Input per day: log rain, wet flag, 11 ERA5 and 6 POWER window features (21 UTC cut-off),
core-monsoon-zone anomaly, season harmonics; a station embedding is concatenated before the head.
  --dev    development out-of-fold predictions on the five folds (2001-2014 only)
  --final  refit on 2001-2014 (train end 2014-12-01), predict 2015-2024, isotonic calibration from
           the development OOF; run only after --dev and after the architecture settings below
           are frozen (they are fixed constants here, not tuned on the test years).
Outputs (reports/results): dev_oof_seq/<model>.parquet, dev_sequence.csv, test_preds_seq.parquet
"""

from __future__ import annotations

import argparse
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

warnings.filterwarnings("ignore")
OUT = ROOT / "reports" / "results"
L = 30
EPOCHS, BATCH, LR, HIDDEN = 12, 1024, 2e-3, 64
SEEDS_FINAL = 3
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ERA5 = ["rain_sum", "rain_last6", "T_mean", "RH_mean", "TD_mean", "PS_mean", "P_change24", "CLD_mean",
        "WS_mean", "SW_mean", "VPD_mean"]
POWER = ["rain_sum", "QV_mean", "RH_mean", "T_mean", "PS_mean", "WS_mean"]
TRAIN_END = pd.Timestamp("2014-12-01")


def channels(df: pd.DataFrame) -> list[str]:
    return (["r_lag0", "r_wet_lag0"] + ["e_" + c for c in ERA5] + ["p_" + c for c in POWER]
            + ["g_cmz", "c_doy_sin", "c_doy_cos"])


def build(df: pd.DataFrame):
    """Windows (N, L, C), station ids and row index; rows with a full 30-day history only."""
    ch = channels(df)
    x = df[ch].to_numpy(np.float32).copy()
    x[:, 0] = np.log1p(np.maximum(x[:, 0], 0))
    x = np.nan_to_num(x)
    st = df["station"].to_numpy()
    starts = {s: np.where(st == s)[0] for s in np.unique(st)}
    xs, rows = [], []
    for idx in starts.values():
        v = x[idx]
        for k in range(L - 1, len(idx)):
            rows.append(idx[k])
        w = np.lib.stride_tricks.sliding_window_view(v, (L, v.shape[1]))[:, 0]
        xs.append(w)
    return np.concatenate(xs).astype(np.float32), np.array(rows)


class Net(nn.Module):
    def __init__(self, kind: str, n_ch: int, n_stations: int):
        super().__init__()
        self.kind = kind
        self.emb = nn.Embedding(n_stations, 8)
        if kind == "dlinear":
            self.core = nn.Linear(L * n_ch, HIDDEN)
        elif kind in ("gru", "lstm"):
            self.core = (nn.GRU if kind == "gru" else nn.LSTM)(n_ch, HIDDEN, batch_first=True, num_layers=1)
        elif kind == "tcn":
            layers, c = [], n_ch
            for d in (1, 2, 4, 8):
                layers += [nn.Conv1d(c, HIDDEN, 3, padding=2 * d, dilation=d), nn.GELU()]
                c = HIDDEN
            self.core = nn.Sequential(*layers)
        else:
            self.proj = nn.Linear(n_ch, HIDDEN)
            self.pos = nn.Parameter(torch.zeros(1, L, HIDDEN))
            self.core = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(HIDDEN, 4, 128, 0.1, batch_first=True), num_layers=2)
        self.head = nn.Sequential(nn.Linear(HIDDEN + 8, 32), nn.GELU(), nn.Dropout(0.1), nn.Linear(32, 1))

    def forward(self, x, s):
        if self.kind == "dlinear":
            h = torch.relu(self.core(x.flatten(1)))
        elif self.kind in ("gru", "lstm"):
            h = self.core(x)[0][:, -1]
        elif self.kind == "tcn":
            h = self.core(x.transpose(1, 2))[:, :, L - 1]
        else:
            h = self.core(self.proj(x) + self.pos)[:, -1]
        return self.head(torch.cat([h, self.emb(s)], 1)).squeeze(1)


def train_predict(kind, xtr, str_, ytr, xte, ste, seed, n_stations):
    torch.manual_seed(seed)
    mu, sd = xtr.mean((0, 1)), xtr.std((0, 1)) + 1e-6
    xt = torch.tensor((xtr - mu) / sd, device=DEV)
    xe = torch.tensor((xte - mu) / sd, device=DEV)
    st_t, st_e = torch.tensor(str_, device=DEV), torch.tensor(ste, device=DEV)
    yt = torch.tensor(ytr, dtype=torch.float32, device=DEV)
    net = Net(kind, xtr.shape[2], n_stations).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * ((len(xt) + BATCH - 1) // BATCH))
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(EPOCHS):
        net.train()
        perm = torch.randperm(len(xt), device=DEV)
        for i in range(0, len(xt), BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad()
            loss_fn(net(xt[b], st_t[b]), yt[b]).backward()
            opt.step()
            sched.step()
    net.eval()
    with torch.no_grad():
        return torch.cat([torch.sigmoid(net(xe[i:i + 4096], st_e[i:i + 4096])) for i in range(0, len(xe), 4096)]).cpu().numpy()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--models", default="dlinear,gru,lstm,tcn,transformer")
    args = ap.parse_args(argv)
    kinds = args.models.split(",")
    df = pd.read_parquet(DATA_PROCESSED / "features_v2.parquet")
    df = df[df["y"].notna()].reset_index(drop=True)
    x_all, rows = build(df)
    sub = df.iloc[rows].reset_index(drop=True)
    stations = sorted(sub["station"].unique())
    sid = sub["station"].map({s: i for i, s in enumerate(stations)}).to_numpy(np.int64)
    y = sub["y"].to_numpy()
    (OUT / "dev_oof_seq").mkdir(parents=True, exist_ok=True)
    dev_mask = (sub["date"] <= cv.DEV_END).to_numpy()
    print(sub.shape, x_all.shape, DEV, flush=True)

    if args.dev:
        rows_out = []
        d = sub[dev_mask].reset_index(drop=True)
        clim = np.full(len(d), np.nan)
        for tr, va in cv.fold_masks(d["date"]):
            clim[va] = cv.climatology(d[tr], d[va])
        ok = ~np.isnan(clim)
        xd, sd_, yd = x_all[dev_mask], sid[dev_mask], y[dev_mask]
        for kind in kinds:
            t0 = time.time()
            oof = cv.run_cv(lambda tr, va, kind=kind: train_predict(
                kind, xd[tr], sd_[tr], yd[tr], xd[va], sd_[va], 0, len(stations)), d["date"])
            pd.DataFrame({"station": d["station"], "date": d["date"], "y": yd, "p": oof}).to_parquet(
                OUT / "dev_oof_seq" / f"{kind}.parquet", index=False)
            s = cv.score(yd[ok], oof[ok], clim[ok])
            rows_out.append({"model": kind, "brier": s["brier"], "bss_vs_clim": s["bss"], "auc": s["auc"],
                             "logloss": s["logloss"], "ece": s["ece"], "seconds": round(time.time() - t0)})
            print(rows_out[-1], flush=True)
            pd.DataFrame(rows_out).round(5).to_csv(OUT / "dev_sequence.csv", index=False)

    if args.final:
        tr = (sub["date"] <= TRAIN_END).to_numpy()
        te = ((sub["date"] >= "2015-01-01") & (sub["date"] <= "2024-12-31")).to_numpy()
        out = sub.loc[te, ["station", "date", "y", "y_mm"]].reset_index(drop=True)
        for kind in kinds:
            raw = np.mean([train_predict(kind, x_all[tr], sid[tr], y[tr], x_all[te], sid[te], s, len(stations))
                           for s in range(SEEDS_FINAL)], axis=0)
            o = pd.read_parquet(OUT / "dev_oof_seq" / f"{kind}.parquet").dropna(subset=["p"])
            iso = IsotonicRegression(out_of_bounds="clip", y_min=cv.EPS, y_max=1 - cv.EPS).fit(o["p"], o["y"])
            out[kind], out[kind + "_cal"] = raw, iso.predict(raw)
            print("final", kind, flush=True)
        out.to_parquet(OUT / "test_preds_seq.parquet", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
