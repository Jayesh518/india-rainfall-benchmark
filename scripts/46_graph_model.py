"""Stage 46 (Phase 10, E5): spatiotemporal graph model over the 34 stations.

Per station a shared GRU encodes the last 30 days of the 22 daily channels (same inputs as stage 42,
21 UTC cut-off). Station states are then mixed over a k-nearest-neighbour graph (k=5, inverse-distance
weights, self loop) with two residual graph-convolution layers, and a head gives the next-day wet
probability per station. Ablation "nograph" uses the identity matrix instead of the graph (same
parameters, no spatial mixing), so the gain attributable to the graph is measured directly.
  --dev    out-of-fold predictions on the five development folds (2001-2014)
  --final  fit on rows to 2014-12-01, predict 2015-2024 (3 seeds), isotonic from dev OOF
Outputs (reports/results): dev_oof_graph/<kind>.parquet, dev_graph.csv, test_preds_graph.parquet
"""

# ruff: noqa: N806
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

from indiarain.config import DATA_PROCESSED, ROOT, STATIONS
from indiarain.evaluation import cv

warnings.filterwarnings("ignore")
OUT = ROOT / "reports" / "results"
L, EPOCHS, DAYS_PER_BATCH, LR, HIDDEN, K = 30, 20, 32, 2e-3, 64, 5
SEEDS_FINAL = 3
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TRAIN_END = pd.Timestamp("2014-12-01")
ERA5 = ["rain_sum", "rain_last6", "T_mean", "RH_mean", "TD_mean", "PS_mean", "P_change24", "CLD_mean",
        "WS_mean", "SW_mean", "VPD_mean"]
POWER = ["rain_sum", "QV_mean", "RH_mean", "T_mean", "PS_mean", "WS_mean"]
CH = (["r_lag0", "r_wet_lag0"] + ["e_" + c for c in ERA5] + ["p_" + c for c in POWER]
      + ["g_cmz", "c_doy_sin", "c_doy_cos"])


def adjacency(names: list[str], graph: bool) -> torch.Tensor:
    n = len(names)
    if not graph:
        return torch.eye(n)
    meta = {s.name: s for s in STATIONS}
    a = np.zeros((n, n), np.float32)
    for i, u in enumerate(names):
        d = np.array([np.hypot(meta[v].lat - meta[u].lat,
                               (meta[v].lon - meta[u].lon) * np.cos(np.radians(meta[u].lat))) for v in names])
        d[i] = np.inf
        for j in np.argsort(d)[:K]:
            a[i, j] = 1 / max(d[j], 0.5)
        a[i] /= a[i].sum()
    return torch.tensor(0.5 * np.eye(n, dtype=np.float32) + 0.5 * a)


class Net(nn.Module):
    def __init__(self, n_ch: int, n_st: int, adj: torch.Tensor):
        super().__init__()
        self.register_buffer("adj", adj)
        self.emb = nn.Embedding(n_st, 8)
        self.gru = nn.GRU(n_ch, HIDDEN, batch_first=True)
        self.g1, self.g2 = nn.Linear(HIDDEN, HIDDEN), nn.Linear(HIDDEN, HIDDEN)
        self.head = nn.Sequential(nn.Linear(HIDDEN + 8, 32), nn.GELU(), nn.Dropout(0.1), nn.Linear(32, 1))

    def forward(self, x):  # x: (B, S, L, C)
        b, s, ln, c = x.shape
        h = self.gru(x.reshape(b * s, ln, c))[0][:, -1].reshape(b, s, -1)
        h = h + torch.relu(self.g1(self.adj @ h))
        h = h + torch.relu(self.g2(self.adj @ h))
        e = self.emb.weight.unsqueeze(0).expand(b, -1, -1)
        return self.head(torch.cat([h, e], -1)).squeeze(-1)


def windows(d: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """d: (T, S, C) on device; idx: (B,) day indices -> (B, S, L, C)."""
    off = torch.arange(-L + 1, 1, device=d.device)
    return d[(idx[:, None] + off[None]).clamp(min=0)].permute(0, 2, 1, 3)


def fit_predict(d, y, ym, adj, tr_days, te_days, seed, n_st):
    torch.manual_seed(seed)
    tr = torch.tensor(tr_days, device=DEV)
    mu = d[tr].mean((0, 1), keepdim=True)
    sd = d[tr].std((0, 1), keepdim=True) + 1e-6
    dn = (d - mu) / sd
    net = Net(d.shape[2], n_st, adj).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-2)
    steps = EPOCHS * ((len(tr_days) + DAYS_PER_BATCH - 1) // DAYS_PER_BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps)
    lossf = nn.BCEWithLogitsLoss(reduction="none")
    for _ in range(EPOCHS):
        net.train()
        perm = tr[torch.randperm(len(tr), device=DEV)]
        for i in range(0, len(perm), DAYS_PER_BATCH):
            b = perm[i:i + DAYS_PER_BATCH]
            opt.zero_grad()
            m = ym[b]
            ((lossf(net(windows(dn, b)), y[b]) * m).sum() / m.sum()).backward()
            opt.step()
            sched.step()
    net.eval()
    te = torch.tensor(te_days, device=DEV)
    with torch.no_grad():
        return torch.cat([torch.sigmoid(net(windows(dn, te[i:i + 64]))) for i in range(0, len(te), 64)]).cpu().numpy()


def main(argv=None) -> int:
    global EPOCHS, HIDDEN
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--kinds", default="graph,nograph")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--hidden", type=int, default=HIDDEN)
    ap.add_argument("--tag", default="")
    args = ap.parse_args(argv)
    EPOCHS, HIDDEN = args.epochs, args.hidden
    kinds = args.kinds.split(",")
    df = pd.read_parquet(DATA_PROCESSED / "features_v2.parquet")
    names = sorted(df["station"].unique())
    dates = np.sort(df["date"].unique())
    di = {d: i for i, d in enumerate(dates)}
    si = {s: i for i, s in enumerate(names)}
    T, S = len(dates), len(names)
    ti, sj = df["date"].map(di).to_numpy(), df["station"].map(si).to_numpy()
    x = df[CH].to_numpy(np.float32).copy()
    x[:, 0] = np.log1p(np.maximum(x[:, 0], 0))
    D = np.zeros((T, S, len(CH)), np.float32)
    D[ti, sj] = np.nan_to_num(x)
    Y = np.zeros((T, S), np.float32)
    M = np.zeros((T, S), np.float32)
    ok = df["y"].notna().to_numpy()
    Y[ti[ok], sj[ok]] = df["y"].to_numpy()[ok]
    M[ti[ok], sj[ok]] = 1
    d_t, y_t, m_t = (torch.tensor(a, device=DEV) for a in (D, Y, M))
    days = pd.Series(pd.to_datetime(dates))
    long = df[ok][["station", "date", "y", "y_mm"]].reset_index(drop=True)
    long["t"] = long["date"].map(di).to_numpy()
    long["s"] = long["station"].map(si).to_numpy()
    (OUT / "dev_oof_graph").mkdir(parents=True, exist_ok=True)
    print(D.shape, DEV, flush=True)

    if args.dev:
        rows = []
        dev_long = long[long["date"] <= cv.DEV_END].reset_index(drop=True)
        clim = np.full(len(dev_long), np.nan)
        for tr, va in cv.fold_masks(dev_long["date"]):
            clim[va] = cv.climatology(dev_long[tr], dev_long[va])
        for kind in kinds:
            t0 = time.time()
            adj = adjacency(names, kind == "graph").to(DEV)
            oof = np.full((T, S), np.nan)
            for tr, va in cv.fold_masks(days):
                oof[va] = fit_predict(d_t, y_t, m_t, adj, np.where(tr)[0], np.where(va)[0], 0, S)[:, :]
            p = oof[dev_long["t"].to_numpy(), dev_long["s"].to_numpy()]
            pd.DataFrame({"station": dev_long["station"], "date": dev_long["date"], "y": dev_long["y"],
                          "p": p}).to_parquet(OUT / "dev_oof_graph" / f"{kind}{args.tag}.parquet", index=False)
            m = ~np.isnan(clim) & ~np.isnan(p)
            sc = cv.score(dev_long["y"].to_numpy()[m], p[m], clim[m])
            rows.append({"model": kind, "brier": sc["brier"], "bss_vs_clim": sc["bss"], "auc": sc["auc"],
                         "ece": sc["ece"], "seconds": round(time.time() - t0)})
            print(rows[-1], flush=True)
            pd.DataFrame(rows).round(5).to_csv(OUT / f"dev_graph{args.tag}.csv", index=False)

    if args.final:
        te_mask = ((long["date"] >= "2015-01-01") & (long["date"] <= "2024-12-31")).to_numpy()
        lt = long[te_mask]
        out = lt[["station", "date", "y", "y_mm"]].reset_index(drop=True)
        tr_d = np.where((days <= TRAIN_END).to_numpy() & (np.arange(T) >= L))[0]
        te_d = np.where(((days >= "2015-01-01") & (days <= "2024-12-31")).to_numpy())[0]
        for kind in kinds:
            adj = adjacency(names, kind == "graph").to(DEV)
            res = np.mean([fit_predict(d_t, y_t, m_t, adj, tr_d, te_d, s, S) for s in range(SEEDS_FINAL)], axis=0)
            raw = np.full((T, S), np.nan)
            raw[te_d] = res
            r = raw[lt["t"].to_numpy(), lt["s"].to_numpy()]
            o = pd.read_parquet(OUT / "dev_oof_graph" / f"{kind}{args.tag}.parquet").dropna(subset=["p"])
            iso = IsotonicRegression(out_of_bounds="clip", y_min=cv.EPS, y_max=1 - cv.EPS).fit(o["p"], o["y"])
            out["g_" + kind], out["g_" + kind + "_cal"] = r, iso.predict(r)
            print("final", kind, flush=True)
        out.to_parquet(OUT / "test_preds_graph.parquet", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
