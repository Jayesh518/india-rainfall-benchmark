"""Stage 35 (Phase 4, E0): statistical baselines on development folds, IMD rainfall only.

For every baseline and every training-window start (1901, 1951, 1981, 2001) the five development
folds give out-of-fold probabilities for 2005-2014; the best window per baseline is chosen by
Brier score on those folds and recorded. The 2015-2024 test years are never read.

Outputs (reports/results): baselines_dev.csv (all baselines x windows), baselines_dev_best.csv,
baselines_oof.parquet (out-of-fold probabilities of the chosen windows), baselines_by_zone.csv
"""

from __future__ import annotations

import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from indiarain.config import DATA_INTERIM, DATA_PROCESSED, RAINY_DAY_MM, ROOT, STATIONS
from indiarain.evaluation import cv
from indiarain.models.baselines import BASELINES

warnings.filterwarnings("ignore")
OUT = ROOT / "reports" / "results"
WINDOWS = (1901, 1951, 1981, 2001)
ZONE = {s.name: s.zone for s in STATIONS}


def history(station_rain: pd.DataFrame) -> pd.DataFrame:
    h = station_rain.sort_values("date").reset_index(drop=True)
    h["wet"] = (h["rain_mm"] >= RAINY_DAY_MM).astype(float)
    h["y"] = h["wet"].shift(-1)
    return h


def station_oof(h: pd.DataFrame, name: str, start: int) -> pd.DataFrame:
    fn = BASELINES[name]
    dates = h["date"]
    rows = []
    for a, b in cv.DEV_FOLDS:
        v0 = pd.Timestamp(f"{a}-01-01")
        val = ((dates >= v0) & (dates <= pd.Timestamp(f"{b}-12-31"))).to_numpy()
        train = ((dates >= pd.Timestamp(f"{start}-01-01")) & (dates < v0 - pd.Timedelta(days=cv.PURGE_DAYS))).to_numpy()
        p = fn(h, train, val)
        rows.append(pd.DataFrame({"date": dates[val].to_numpy(), "p": p}))
    return pd.concat(rows)


def run_baseline(station: str, h: pd.DataFrame, name: str, start: int) -> pd.DataFrame:
    # statistical models that need long fits only get the windows that make sense
    out = station_oof(h, name, start)
    out["station"], out["baseline"], out["start"] = station, name, start
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rain = pd.read_parquet(DATA_INTERIM / "d1_station_rain.parquet")
    rain["date"] = pd.to_datetime(rain["date"])
    names = sorted(s.name for s in STATIONS if s.name != "Port Blair")
    hist = {st: history(rain[rain["station"] == st]) for st in names}

    dev = pd.read_parquet(DATA_PROCESSED / "features_v2.parquet", columns=["station", "date", "y", "y_mm"])
    dev = dev[dev["y"].notna() & (dev["date"] >= "2005-01-01") & (dev["date"] <= cv.DEV_END)]
    dev = dev.reset_index(drop=True)
    y = dev["y"].to_numpy()

    cheap = [b for b in BASELINES if b not in ("hmm3", "sarimax")]
    plan = [(b, w) for b in cheap for w in WINDOWS] + [("hmm3", w) for w in (1951, 1981, 2001)] \
        + [("sarimax", 2001)]
    results, t0 = [], time.time()
    for name, start in plan:
        jobs = [delayed(run_baseline)(st, hist[st], name, start) for st in names]
        oof = pd.concat(Parallel(n_jobs=10)(jobs))
        m = dev.merge(oof, on=["station", "date"], how="left")
        results.append(m.assign(baseline=name, start=start)[["station", "date", "p", "baseline", "start"]])
        print(f"{name:<18} {start}  {time.time() - t0:6.0f}s", flush=True)
    allp = pd.concat(results, ignore_index=True)

    # reference forecast: station day-of-year climatology fitted on each fold's training years
    ref_oof = allp[(allp["baseline"] == "climatology_doy") & (allp["start"] == 2001)]
    ref = dev[["station", "date"]].merge(ref_oof[["station", "date", "p"]], on=["station", "date"])["p"].to_numpy()
    blocks = cv.block_ids(dev["date"])
    loss_ref = (ref - y) ** 2

    rows = []
    for (name, start), g in allp.groupby(["baseline", "start"]):
        p = g.set_index(["station", "date"]).loc[list(zip(dev["station"], dev["date"], strict=True)), "p"].to_numpy()
        s = cv.score(y, p, ref)
        _, lo, hi = cv.block_bootstrap(blocks, (np.clip(p, cv.EPS, 1 - cv.EPS) - y) ** 2, loss_ref)
        rows.append({"baseline": name, "train_from": start, **{k: s[k] for k in
                     ("brier", "bss", "logloss", "auc", "ece", "hss", "csi", "pod", "far")},
                     "gain_vs_clim2001_lo": lo, "gain_vs_clim2001_hi": hi})
    res = pd.DataFrame(rows).sort_values(["baseline", "brier"])
    res.round(5).to_csv(OUT / "baselines_dev.csv", index=False)
    best = res.loc[res.groupby("baseline")["brier"].idxmin()].sort_values("brier")
    best.round(5).to_csv(OUT / "baselines_dev_best.csv", index=False)
    print(best.round(4).to_string(index=False))

    chosen = allp.merge(best[["baseline", "train_from"]], left_on=["baseline", "start"],
                        right_on=["baseline", "train_from"])
    wide = chosen.pivot_table(index=["station", "date"], columns="baseline", values="p").reset_index()
    wide = dev.merge(wide, on=["station", "date"], how="left")
    wide.to_parquet(OUT / "baselines_oof.parquet", index=False)

    zones = []
    wide["zone"] = wide["station"].map(ZONE)
    for zone, g in wide.groupby("zone"):
        base = g["climatology_doy"].to_numpy()
        for b in best["baseline"]:
            sc = cv.score(g["y"].to_numpy(), g[b].to_numpy(), base)
            zones.append({"zone": zone, "baseline": b, "bss_vs_clim": sc["bss"], "brier": sc["brier"]})
    pd.DataFrame(zones).round(4).to_csv(OUT / "baselines_by_zone.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
