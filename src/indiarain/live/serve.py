"""Live 5-day rain-chance forecast (Phase 16): fetch Open-Meteo, build the same features as
training, run the saved models. Only city coordinates are sent to the API."""

from __future__ import annotations

import json
import threading
import time
from datetime import UTC, datetime, timedelta

import joblib
import numpy as np
import pandas as pd
import requests

from indiarain.config import ROOT, STATIONS
from indiarain.data.d4_openmeteo_hourly import HOURLY
from indiarain.live import features as lf

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
MODEL_DIR = ROOT / "models" / "live"
CACHE_SECONDS = 1800
_META = {s.name: s for s in STATIONS if s.name != "Port Blair"}
_cache: dict[str, tuple[float, dict]] = {}
_bundles: dict[int, dict] = {}
_load_lock = threading.Lock()


class LiveError(RuntimeError):
    """The weather API or the saved models could not be used."""


def cities() -> list[str]:
    return sorted(_META)


def issue_date(now: datetime) -> pd.Timestamp:
    """Latest date t whose forecast could be issued: 03 UTC on t has passed."""
    return pd.Timestamp((now - timedelta(hours=3)).date())


def fetch(lat: float, lon: float) -> dict:
    try:
        r = requests.get(FORECAST_URL, timeout=30, params={
            "latitude": lat, "longitude": lon, "timezone": "UTC", "past_days": 12, "forecast_days": 7,
            "hourly": ",".join(HOURLY), "daily": "precipitation_sum,precipitation_probability_max"})
        r.raise_for_status()
        return r.json()
    except (requests.RequestException, ValueError) as err:
        raise LiveError(f"weather API request failed: {type(err).__name__}") from err


def to_hourly(payload: dict, station: str, t: pd.Timestamp) -> pd.DataFrame:
    """Hourly frame up to 21 UTC on t-1: nothing later may reach the features."""
    h = payload["hourly"]
    df = pd.DataFrame({k: h[k] for k in HOURLY})
    df.insert(0, "time", pd.to_datetime(h["time"]))
    df.insert(0, "station", station)
    return df[df["time"] <= t - pd.Timedelta(hours=3)].reset_index(drop=True)


def feature_row(hourly: pd.DataFrame, t: pd.Timestamp, clim: dict) -> pd.DataFrame:
    tab = lf.daily_table(hourly)
    row = tab[tab["date"] == t].reset_index(drop=True)
    if row.empty:
        raise LiveError("the weather API has not published a full day of data yet")
    row = pd.concat([row, lf.calendar(row)], axis=1)
    for h in lf.HORIZONS:
        doy = min((t + pd.Timedelta(days=h - 1)).dayofyear, 365) - 1
        row[f"c_normal_h{h}"] = clim[row["station"].iloc[0]][doy]
    return row


def _single_thread(model) -> None:
    """One row per call: thread pools only add waiting, badly so on a busy machine."""
    # only n_jobs: a fitted CatBoost refuses any change, and it has no such key
    keys = [k for k in model.get_params() if k.endswith("n_jobs") and "logisticregression" not in k]
    if keys:
        model.set_params(**dict.fromkeys(keys, 1))


def bundle(h: int) -> dict:
    with _load_lock:
        if h not in _bundles:
            f = MODEL_DIR / f"h{h}.joblib"
            if not f.exists():
                raise LiveError("live models are not built yet: run scripts/60_save_live_models.py")
            b = joblib.load(f)
            for m in b["models"].values():
                for e in m["estimators"]:
                    _single_thread(e)
            _bundles[h] = b
    return _bundles[h]


def warm_up() -> None:
    """Load every horizon and predict once, so the first visitor does not wait for it."""
    for h in lf.HORIZONS:
        try:
            b = bundle(h)
        except LiveError:
            return
        for m in b["models"].values():
            for e in m["estimators"]:
                e.predict_proba(np.zeros((1, len(m["columns"])), np.float32))


def predict_horizon(row: pd.DataFrame, h: int) -> dict[str, float]:
    b = bundle(h)
    r = row.rename(columns={f"c_normal_h{h}": "c_normal"})
    out, raw = {}, {}
    for name, m in b["models"].items():
        x = r[m["columns"]].to_numpy(np.float32)
        raw[name] = float(np.mean([e.predict_proba(x)[:, 1][0] for e in m["estimators"]]))
        out[name] = float(m["iso"].predict([raw[name]])[0])
    out["vote_gbm"] = float(np.mean([out[n] for n in b["vote"]]))
    eps = 1e-6
    z = np.array([[np.log(np.clip(raw[n], eps, 1 - eps) / (1 - np.clip(raw[n], eps, 1 - eps))) for n in b["stack_order"]]])
    out["stack"] = float(b["meta_iso"].predict(b["meta"].predict_proba(z)[:, 1])[0])
    return out


def forecast(city: str, now: datetime | None = None) -> dict:
    name = next((c for c in _META if c.casefold() == city.strip().casefold()), None)
    if name is None:
        raise KeyError(city)
    hit = _cache.get(name)
    if now is None and hit and time.time() - hit[0] < CACHE_SECONDS:
        return hit[1]
    now = now or datetime.now(UTC).replace(tzinfo=None)
    s = _META[name]
    payload = fetch(s.lat, s.lon)
    t = issue_date(now)
    hourly = to_hourly(payload, name, t)
    clim = json.loads((ROOT / "reports" / "results" / "live_climatology.json").read_text())
    row = feature_row(hourly, t, clim)
    daily = payload.get("daily", {})
    nwp = {d: (mm, pr) for d, mm, pr in zip(daily.get("time", []), daily.get("precipitation_sum", []),
                                              daily.get("precipitation_probability_max", []), strict=False)}
    days = []
    for h in lf.HORIZONS:
        d = t + pd.Timedelta(days=h - 1)
        mm, pr = nwp.get(d.strftime("%Y-%m-%d"), (None, None))
        days.append({"h": h, "date": d.strftime("%Y-%m-%d"), "usual": float(row[f"c_normal_h{h}"].iloc[0]),
                     "models": predict_horizon(row, h), "open_meteo_mm": mm, "open_meteo_prob": None if pr is None else pr / 100})
    recent = hourly.assign(day=hourly["time"].dt.strftime("%Y-%m-%d")).groupby("day").agg(
        rain=("precipitation", "sum"), temp=("temperature_2m", "mean"), rh=("relative_humidity_2m", "mean"),
        pressure=("pressure_msl", "mean"), cloud=("cloud_cover", "mean"), wind=("wind_speed_10m", "mean"),
        n=("precipitation", "size"))
    recent = recent[recent["n"] == 24].tail(7).drop(columns="n").round(1)
    out = {"city": name, "issued": t.strftime("%Y-%m-%d"), "fetched_utc": now.strftime("%Y-%m-%d %H:%M"),
           "days": days, "past_week": [{"date": d, **v} for d, v in recent.to_dict("index").items()]}
    _cache[name] = (time.time(), out)
    return out
