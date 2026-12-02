"""Stage 50: export the headline test-year table to results/metrics.csv (feeds the README table).

Takes the calibrated forecasts from reports/results/test_main.csv (scored once on 2015-2024), the
reference baselines, and the sequence and graph models from test_sequence.csv.
"""

from __future__ import annotations

import sys

import pandas as pd

from indiarain.config import ROOT

RES = ROOT / "reports" / "results"
PRIMARY = "rain history + ERA5 + POWER (21 UTC cut-off)"
BASELINE = {"markov1": "rain history", "climatology_doy": "calendar", "persistence": "rain history",
            "logistic_history": "rain history"}


def main() -> int:
    m = pd.read_csv(RES / "test_main.csv")
    cal = m[m["calibrated"] == True].copy()  # noqa: E712
    cal["model"] = cal["model"].str.replace("_cal", "", regex=False)
    base = m[m["model"].isin(BASELINE)].copy()
    rows = pd.concat([cal.assign(predictor_source=PRIMARY), base.assign(predictor_source=base["model"].map(BASELINE))])
    rows = rows.rename(columns={"auc": "roc_auc"})
    seq = pd.read_csv(RES / "test_sequence.csv")
    seq = seq[seq["model"].str.contains("graph|transformer|lstm|gru")].copy()
    seq["model"] = seq["model"].str.replace("_cal", "", regex=False).str.replace("g_graph", "gru_graph_gnn", regex=False).str.replace("g_nograph", "gru_no_graph", regex=False)
    seq = seq.rename(columns={"auc": "roc_auc"}).assign(predictor_source="30-day windows of the same channels")
    cols = ["model", "predictor_source", "bss_vs_clim", "brier", "roc_auc", "ece", "hss", "csi"]
    out = pd.concat([rows.reindex(columns=cols), seq.reindex(columns=cols)]).drop_duplicates("model")
    out = out.sort_values("brier")
    (ROOT / "results").mkdir(exist_ok=True)
    out.round(4).to_csv(ROOT / "results" / "metrics.csv", index=False)
    print(out.round(4).head(20).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
