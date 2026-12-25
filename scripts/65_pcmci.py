"""Stage 65 (Phase 17): PCMCI on monthly climate indices and core-monsoon-zone rainfall. POST HOC.

Variables: core-monsoon-zone rainfall anomaly, Nino3.4, SOI, DMI (month-of-year means removed),
1951-2024. PCMCI with partial correlation, lags 1-6 months, run on all months and with the test
samples restricted to June-September targets. p-values are FDR (Benjamini-Hochberg) corrected.
Linear and monthly: it finds conditional dependence, it does not prove causation.
Writes reports/results/pcmci_links.csv.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from tigramite import data_processing as pp
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.pcmci import PCMCI

from indiarain.config import DATA_RAW, ROOT

OUT = ROOT / "reports" / "results"
VARS = ["rain", "nino34", "soi", "dmi"]


def load() -> pd.DataFrame:
    cmz = pd.read_csv(ROOT / "reports" / "eda" / "cmz_daily_index.csv", parse_dates=["date"])
    rain = cmz.set_index("date")["cmz_mm"].resample("MS").sum().rename("rain")
    hits = list(DATA_RAW.rglob("monthly.csv"))
    idx = pd.read_csv(hits[0], parse_dates=["month"]).set_index("month")
    d = pd.concat([rain, idx[VARS[1:]]], axis=1).dropna()
    d = d[d.index >= "1951-01-01"]
    return d - d.groupby(d.index.month).transform("mean")


def main() -> int:
    d = load()
    full = d.asfreq("MS")
    assert not full.isna().any().any(), "monthly series has gaps"
    values = full.to_numpy()
    jjas = np.repeat(np.isin(full.index.month, [6, 7, 8, 9])[:, None], len(VARS), axis=1)
    rows = []
    for name, mask in (("all months", None), ("JJAS target", ~jjas)):
        frame = pp.DataFrame(values, var_names=VARS, mask=mask)
        test = ParCorr(significance="analytic", mask_type=None if mask is None else "y")
        res = PCMCI(dataframe=frame, cond_ind_test=test, verbosity=0).run_pcmci(tau_min=1, tau_max=6, pc_alpha=0.05, fdr_method="fdr_bh")
        p, v = res["p_matrix"], res["val_matrix"]
        for i, a in enumerate(VARS):
            for lag in range(1, 7):
                rows.append({"sample": name, "from": a, "to": "rain", "lag_months": lag, "partial_corr": v[i, 0, lag], "p_fdr": p[i, 0, lag]})
    r = pd.DataFrame(rows)
    r["significant"] = r["p_fdr"] < 0.01
    r.round(6).to_csv(OUT / "pcmci_links.csv", index=False)
    print(len(d), "months")
    print(r[r.significant].round(4).to_string(index=False) if r.significant.any() else "no significant links into rain")
    print(r.sort_values("p_fdr").head(5).round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
