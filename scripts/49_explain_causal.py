"""Stage 49 (Phase 13, E9): explanation and causal analysis.

Explanation (primary feature set, tuned frozen settings, one refit on rows to 2014-12-01 per model;
nothing is tuned here and no test label is used for fitting):
  * exact TreeSHAP (LightGBM pred_contrib, XGBoost pred_contribs) on a 40,000-row random sample of the
    test years: mean |SHAP| per feature and per feature family, JJAS versus other months;
  * grouped permutation importance (increase in test Brier when a whole family is shuffled within
    station-years blocks of dates);
  * logistic regression |coefficient x std| per family;
  * cross-model attribution agreement: Spearman correlation of the family rankings of LightGBM SHAP,
    XGBoost SHAP, permutation importance and the logistic regression.
Causal part: Granger tests (statsmodels) from monthly Nino3.4, SOI and the Dipole Mode Index to the
monthly core-monsoon-zone rainfall anomaly (1951-2024, JJAS target months, lags 1-6, anomalies
against the month climatology), reported with Holm-corrected p values. PCMCI (tigramite) is not
installed, so full causal discovery is listed as not done.
Outputs (reports/results): shap_features.csv, shap_families.csv, perm_families.csv,
attribution_agreement.csv, granger_indices.csv
"""

from __future__ import annotations

import json
import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import xgboost as xgb
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

from indiarain.config import DATA_PROCESSED, ROOT
from indiarain.features.sets import feature_set
from indiarain.models import zoo

warnings.filterwarnings("ignore")
OUT = ROOT / "reports" / "results"
RAW = ROOT / "data" / "raw" / "d5_indices"
FAMILY = {"r_": "rain history", "c_": "calendar and station", "g_": "regional state", "e_": "ERA5 windows",
          "p_": "POWER windows", "i_": "IMDAA", "t_": "indices"}


def family(col: str) -> str:
    return FAMILY.get(col[:2], "other")


def main() -> int:
    df = pd.read_parquet(DATA_PROCESSED / "features_v2.parquet")
    df = df[df["y"].notna()].reset_index(drop=True)
    feats = feature_set("R+ERA5+POWER", list(df.columns))
    tr = df["date"] <= "2014-12-01"
    te = (df["date"] >= "2015-01-01") & (df["date"] <= "2024-12-31")
    y_tr, y_te = df.loc[tr, "y"].to_numpy(), df.loc[te, "y"].to_numpy()
    tuned = json.loads((OUT / "tuned_params.json").read_text())
    x_tr, x_te = df.loc[tr, feats].to_numpy(np.float32), df.loc[te, feats].to_numpy(np.float32)
    rng = np.random.default_rng(0)
    samp = np.sort(rng.choice(len(x_te), 40000, replace=False))
    month = df.loc[te, "date"].dt.month.to_numpy()[samp]
    jjas = np.isin(month, [6, 7, 8, 9])

    lg = zoo.make("lightgbm", tuned["lightgbm"], 0).fit(x_tr, y_tr)
    xg = zoo.make("xgboost", tuned["xgboost"], 0).fit(x_tr, y_tr)
    shap_lg = lg.booster_.predict(x_te[samp], pred_contrib=True)[:, :-1]
    xg_booster = xg.get_booster()
    shap_xg = xg_booster.predict(xgb.DMatrix(x_te[samp]), pred_contribs=True)[:, :-1]
    tab = pd.DataFrame({"feature": feats, "family": [family(c) for c in feats],
                        "mean_abs_shap_lightgbm": np.abs(shap_lg).mean(0), "mean_abs_shap_xgboost": np.abs(shap_xg).mean(0),
                        "mean_abs_shap_lgbm_JJAS": np.abs(shap_lg[jjas]).mean(0),
                        "mean_abs_shap_lgbm_other": np.abs(shap_lg[~jjas]).mean(0)})
    tab.sort_values("mean_abs_shap_lightgbm", ascending=False).round(5).to_csv(OUT / "shap_features.csv", index=False)
    fam = tab.groupby("family")[[c for c in tab.columns if c.startswith("mean_abs")]].sum()
    print(tab.sort_values("mean_abs_shap_lightgbm", ascending=False).head(15).round(4).to_string(index=False))

    # grouped permutation importance on the test years (LightGBM)
    p0 = lg.predict_proba(x_te)[:, 1]
    base = np.mean((p0 - y_te) ** 2)
    perm = {}
    fams = pd.Series([family(c) for c in feats])
    for f in sorted(fams.unique()):
        idx = np.where(fams == f)[0]
        incs = []
        for rep in range(3):
            xp = x_te.copy()
            order = np.random.default_rng(rep).permutation(len(xp))
            xp[:, idx] = xp[order][:, idx]
            incs.append(np.mean((lg.predict_proba(xp)[:, 1] - y_te) ** 2) - base)
        perm[f] = float(np.mean(incs))
    fam["permutation_brier_increase"] = pd.Series(perm)

    # logistic regression importance per family
    lin_cols = zoo.columns_for("logistic_l2", feats)
    lin = zoo.make("logistic_l2", tuned.get("logistic_l2", {}), 0).fit(df.loc[tr, lin_cols].to_numpy(np.float32), y_tr)
    def find_coef(m):
        if hasattr(m, "coef_"):
            return m.coef_.ravel()
        for sub in getattr(m, "named_steps", {}).values():
            c = find_coef(sub)
            if c is not None:
                return c
        return None

    coef = find_coef(lin)  # inputs are standardised inside the pipeline, so |coef| is per-sd importance
    if coef is not None:
        imp = pd.Series(np.abs(coef), index=lin_cols)
        fam["logistic_abs_coef_per_sd"] = imp.groupby([family(c) for c in imp.index]).sum()
    fam.round(5).to_csv(OUT / "shap_families.csv")
    fam[["permutation_brier_increase"]].round(6).to_csv(OUT / "perm_families.csv")
    print(fam.round(4).to_string())
    cols = [c for c in ("mean_abs_shap_lightgbm", "mean_abs_shap_xgboost", "permutation_brier_increase",
                        "logistic_abs_coef_per_sd") if c in fam]
    agree = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            rho, p = spearmanr(fam[a], fam[b])
            agree.append({"a": a, "b": b, "spearman_family_rank": rho, "p": p})
    pd.DataFrame(agree).round(4).to_csv(OUT / "attribution_agreement.csv", index=False)
    print(pd.DataFrame(agree).round(3).to_string(index=False))

    # Granger tests, indices -> monthly core-monsoon-zone rainfall anomaly
    cmz = pd.read_csv(ROOT / "reports" / "eda" / "cmz_daily_index.csv", parse_dates=["date"])
    m = cmz.set_index("date")["cmz_mm"].resample("MS").sum().to_frame("rain")
    m["anom"] = m["rain"] - m.groupby(m.index.month)["rain"].transform("mean")
    idx = pd.read_csv(RAW / "monthly.csv", parse_dates=["month"]).set_index("month")
    rows = []
    for name in ("nino34", "soi", "dmi"):
        d = pd.concat([m["anom"], idx[name]], axis=1, keys=["rain", "x"]).dropna()
        d = d[d.index >= "1951-01-01"]
        d["x"] = d["x"] - d.groupby(d.index.month)["x"].transform("mean")
        for target_name in ("all months", "JJAS target"):
            for lag in range(1, 7):
                dd = d.copy()
                dd["rain_t"] = dd["rain"]
                dd["x_lag"] = dd["x"].shift(lag)
                dd["r_lag"] = dd["rain"].shift(lag)
                dd = dd.dropna()
                if target_name == "JJAS target":
                    dd = dd[dd.index.month.isin([6, 7, 8, 9])]
                if len(dd) < 50:
                    continue
                z = dd[["rain_t", "x_lag", "r_lag"]].to_numpy()
                full = sm.OLS(z[:, 0], sm.add_constant(z[:, 1:])).fit()
                red = sm.OLS(z[:, 0], sm.add_constant(z[:, 2:])).fit()
                f, p, _ = full.compare_f_test(red)
                rows.append({"index": name, "target": target_name, "lag_months": lag, "n": len(dd),
                             "coef_per_sd": float(full.params[1] * z[:, 1].std()), "F": float(f), "p": float(p)})
    g = pd.DataFrame(rows)
    g["p_holm"] = multipletests(g["p"], method="holm")[1]
    g.round(5).to_csv(OUT / "granger_indices.csv", index=False)
    print(g[g["p_holm"] < 0.05].round(4).to_string(index=False) or "no Holm-significant rows")
    print(g.sort_values("p").head(8).round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
