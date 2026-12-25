"""Stage 61 (Phase 16): how much do live inputs differ from the ERA5 training inputs?

Fetches Open-Meteo's archived forecast-model hourly data for 2023-2024 (the same source family the
live service reads), runs the saved models on it, and compares with the ERA5-input test predictions
on the same rows. Writes reports/results/live_shift.csv and site/data/live_shift.json.
"""

from __future__ import annotations

import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
import requests

from indiarain.config import DATA_RAW, ROOT, STATIONS
from indiarain.data.d4_openmeteo_hourly import HOURLY
from indiarain.live import features as lf

URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
RAW = DATA_RAW / "d6_openmeteo_hfc"
RES = ROOT / "reports" / "results"
START, END = "2022-12-01", "2024-12-31"


def fetch(st) -> pd.DataFrame:
    f = RAW / f"{st.name.replace(' ', '_')}.parquet"
    if f.exists():
        return pd.read_parquet(f)
    for attempt in range(6):
        r = requests.get(URL, timeout=300, params={"latitude": st.lat, "longitude": st.lon, "start_date": START,
                                                   "end_date": END, "timezone": "UTC", "hourly": ",".join(HOURLY)})
        if r.status_code == 429:
            time.sleep(65 * (attempt + 1))
            continue
        r.raise_for_status()
        h = r.json()["hourly"]
        d = pd.DataFrame({k: h[k] for k in HOURLY})
        d.insert(0, "time", pd.to_datetime(h["time"]))
        d.to_parquet(f, index=False)
        time.sleep(1.5)
        return d
    raise RuntimeError("rate limited: run again later (downloads are resumable)")


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    frames = []
    for s in STATIONS:
        if s.name == "Port Blair":
            continue
        frames.append(fetch(s).assign(station=s.name))
        print("got", s.name, flush=True)
    tab = lf.daily_table(pd.concat(frames, ignore_index=True))
    tab = tab[(tab["date"] >= "2023-01-01") & (tab["date"] <= "2024-12-31")].reset_index(drop=True)
    tab = pd.concat([tab, lf.calendar(tab)], axis=1)
    clim = json.loads((RES / "live_climatology.json").read_text())
    for h in lf.HORIZONS:
        doy = np.minimum((tab["date"] + pd.Timedelta(days=h - 1)).dt.dayofyear.to_numpy(), 365) - 1
        tab[f"c_normal_h{h}"] = np.array([clim[s][k] for s, k in zip(tab["station"], doy, strict=True)], dtype=np.float32)
    rows = []
    for h in lf.HORIZONS:
        b = joblib.load(ROOT / "models" / "live" / f"h{h}.joblib")
        r = tab.rename(columns={f"c_normal_h{h}": "c_normal"})
        live, raw = {}, {}
        for name, m in b["models"].items():
            x = r[m["columns"]].to_numpy(np.float32)
            raw[name] = np.mean([e.predict_proba(x)[:, 1] for e in m["estimators"]], axis=0)
            live[name] = m["iso"].predict(raw[name])
        eps = 1e-6
        z = np.column_stack([np.log(np.clip(raw[n], eps, 1 - eps) / (1 - np.clip(raw[n], eps, 1 - eps))) for n in b["stack_order"]])
        live["stack"] = b["meta_iso"].predict(b["meta"].predict_proba(z)[:, 1])
        live["vote_gbm"] = np.mean([live[n] for n in b["vote"]], axis=0)
        lv = pd.DataFrame(live)
        lv["station"], lv["date"] = tab["station"].to_numpy(), tab["date"].to_numpy()
        era = pd.read_parquet(RES / "live_test_preds.parquet")
        era = era[era["h"] == h]
        j = era.merge(lv, on=["station", "date"], suffixes=("_era5", "_live"))
        y = j["y"].to_numpy()
        ref = np.mean((j["climatology"].to_numpy() - y) ** 2)
        for name in live:
            a, c = np.mean((j[name + "_era5"] - y) ** 2), np.mean((j[name + "_live"] - y) ** 2)
            rows.append({"h": h, "model": name, "n": len(j), "brier_era5": a, "brier_live": c,
                         "bss_era5": 1 - a / ref, "bss_live": 1 - c / ref})
        print("h", h, "done", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(RES / "live_shift.csv", index=False)
    (ROOT / "site" / "data" / "live_shift.json").write_text(out.round(5).to_json(orient="records"))
    print(out[out.model.isin(["stack", "lightgbm"])].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
