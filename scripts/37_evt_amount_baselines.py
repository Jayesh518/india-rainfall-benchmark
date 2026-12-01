"""Stage 37 (Phase 4, E0 extras): extreme-value fits and a Tweedie amount baseline, development only.

EVT (per station, fitted on 1901-2004, checked on 2005-2014):
  * GEV on annual maxima -> 10/50/100-year return levels;
  * peaks over threshold (generalised Pareto above the 97th percentile of wet days) -> expected
    number of days >= 64.5 mm per year, compared with the count observed in 2005-2014.
Amount baseline (development folds): Tweedie GLM (power 1.5) of next-day rainfall on season
harmonics and recent rainfall versus the station day-of-year mean; metric RMSE and MAE in mm.
Outputs: reports/results/evt_return_levels.csv, evt_exceedance_check.csv, amount_baselines_dev.csv
"""

from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import genextreme, genpareto
from sklearn.linear_model import TweedieRegressor

from indiarain.config import DATA_INTERIM, HEAVY_RAIN_MM, RAINY_DAY_MM, ROOT, STATIONS
from indiarain.evaluation import cv

warnings.filterwarnings("ignore")
OUT = ROOT / "reports" / "results"


def evt_station(st: str, g: pd.DataFrame) -> tuple[dict, dict]:
    fit = g[g["date"].dt.year <= 2004]
    check = g[(g["date"].dt.year >= 2005) & (g["date"].dt.year <= 2014)]
    ann = fit.groupby(fit["date"].dt.year)["rain_mm"].max().to_numpy()
    shape, loc, scale = genextreme.fit(ann)
    levels = {f"rl_{t}yr_mm": float(genextreme.isf(1 / t, shape, loc, scale)) for t in (10, 50, 100)}
    wet = fit["rain_mm"][fit["rain_mm"] >= RAINY_DAY_MM]
    u = float(np.quantile(wet, 0.97))
    exc = wet[wet > u].to_numpy() - u
    years = fit["date"].dt.year.nunique()
    rate = len(exc) / years
    xi, _, sigma = genpareto.fit(exc, floc=0)
    p_heavy = float(genpareto.sf(HEAVY_RAIN_MM - u, xi, 0, sigma)) if u < HEAVY_RAIN_MM else 1.0
    expected = rate * p_heavy * 10
    observed = int((check["rain_mm"] >= HEAVY_RAIN_MM).sum())
    clim = int((fit["rain_mm"] >= HEAVY_RAIN_MM).sum()) / years * 10
    return (
        {"station": st, "gev_shape": shape, "gev_loc": loc, "gev_scale": scale, **levels,
         "pot_threshold_mm": u, "pot_shape": xi, "pot_scale": sigma},
        {"station": st, "observed_heavy_days_2005_14": observed, "pot_expected": expected,
         "empirical_expected": clim},
    )


def amount_station(st: str, g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("date").reset_index(drop=True)
    r = g["rain_mm"].to_numpy()
    ang = 2 * np.pi * g["date"].dt.dayofyear.to_numpy() / 365.25
    x = np.column_stack([np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang),
                         np.log1p(r), np.log1p(np.r_[0, r[:-1]]), np.log1p(pd.Series(r).rolling(7, min_periods=1).sum())])
    y = np.r_[r[1:], np.nan]
    rows = []
    for a, b in cv.DEV_FOLDS:
        v0 = pd.Timestamp(f"{a}-01-01")
        val = ((g["date"] >= v0) & (g["date"] <= pd.Timestamp(f"{b}-12-31"))).to_numpy()
        tr = ((g["date"] >= "1981-01-01") & (g["date"] < v0 - pd.Timedelta(days=cv.PURGE_DAYS))).to_numpy() & ~np.isnan(y)
        glm = TweedieRegressor(power=1.5, alpha=1e-3, link="log", max_iter=500).fit(x[tr], y[tr])
        doy = np.minimum(g["date"].dt.dayofyear.to_numpy(), 365) - 1
        mean = np.bincount(doy[tr], weights=y[tr], minlength=365) / np.maximum(np.bincount(doy[tr], minlength=365), 1)
        smooth = np.convolve(np.r_[mean[-15:], mean, mean[:15]], np.ones(31) / 31, "valid")
        rows.append(pd.DataFrame({"station": st, "y": y[val], "glm": glm.predict(x[val]), "clim": smooth[doy[val]]}))
    return pd.concat(rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rain = pd.read_parquet(DATA_INTERIM / "d1_station_rain.parquet")
    rain["date"] = pd.to_datetime(rain["date"])
    names = sorted(s.name for s in STATIONS if s.name != "Port Blair")
    groups = {st: rain[rain["station"] == st] for st in names}
    res = Parallel(n_jobs=8)(delayed(evt_station)(st, g) for st, g in groups.items())
    pd.DataFrame([a for a, _ in res]).round(3).to_csv(OUT / "evt_return_levels.csv", index=False)
    chk = pd.DataFrame([b for _, b in res])
    chk.round(2).to_csv(OUT / "evt_exceedance_check.csv", index=False)
    tot = chk[["observed_heavy_days_2005_14", "pot_expected", "empirical_expected"]].sum()
    print("heavy days 2005-2014 over 34 stations: observed", int(tot.iloc[0]), "| POT expects",
          round(float(tot.iloc[1]), 1), "| plain 1901-2004 frequency expects", round(float(tot.iloc[2]), 1))
    print("stations within a Poisson 95% band of POT expectation:",
          int(sum(abs(o - e) <= 1.96 * np.sqrt(max(e, 1)) for o, e in
                  zip(chk.iloc[:, 1], chk["pot_expected"], strict=True))), "/ 34")

    amt = pd.concat(Parallel(n_jobs=8)(delayed(amount_station)(st, g) for st, g in groups.items())).dropna()
    rows = []
    for name in ("glm", "clim"):
        rows.append({"model": "tweedie_glm" if name == "glm" else "climatology_mean",
                     "rmse_mm": float(np.sqrt(np.mean((amt[name] - amt["y"]) ** 2))),
                     "mae_mm": float(np.mean(np.abs(amt[name] - amt["y"])))})
    out = pd.DataFrame(rows).round(3)
    out.to_csv(OUT / "amount_baselines_dev.csv", index=False)
    print(out.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
