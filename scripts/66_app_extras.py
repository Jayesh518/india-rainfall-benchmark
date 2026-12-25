"""Stage 66 (Phase 17): ONNX export, latency table and drift report.

ONNX: the day-1 live LightGBM seeds, checked against the Python model. Latency: one-row prediction
time of every saved day-1 live model on this machine. Drift: per test year, rain frequency and Brier
of the frozen forecasts, plus the population stability index (PSI) of the 118 main features against
2001-2014. Outputs: models/onnx/ (not committed), reports/results/latency.csv, drift_years.csv,
drift_features.csv.
"""

from __future__ import annotations

import sys
import time
import warnings

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
from onnxmltools import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType

from indiarain.config import DATA_PROCESSED, ROOT

warnings.filterwarnings("ignore")
OUT = ROOT / "reports" / "results"


def final_step(est):
    return est.steps[-1][1] if hasattr(est, "steps") else est


def export_onnx(b) -> None:
    out = ROOT / "models" / "onnx"
    out.mkdir(parents=True, exist_ok=True)
    m = b["models"]["lightgbm"]
    x = np.random.default_rng(0).normal(size=(500, len(m["columns"]))).astype(np.float32)
    for k, est in enumerate(m["estimators"]):
        model = final_step(est)
        onx = convert_lightgbm(model, initial_types=[("x", FloatTensorType([None, x.shape[1]]))], zipmap=False)
        path = out / f"h1_lightgbm_seed{k}.onnx"
        path.write_bytes(onx.SerializeToString())
        p = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"x": x})[1][:, 1]
        diff = float(np.abs(p - model.predict_proba(x)[:, 1]).max())
        assert diff < 1e-4, diff
        print(f"onnx {path.name} max difference {diff:.1e} size {path.stat().st_size / 1e6:.1f} MB")


def latency(b) -> None:
    rows = []
    for name, m in b["models"].items():
        x = np.zeros((1, len(m["columns"])), np.float32)
        for e in m["estimators"]:
            e.predict_proba(x)
        times = []
        for _ in range(30):
            t0 = time.perf_counter()
            for e in m["estimators"]:
                e.predict_proba(x)
            times.append((time.perf_counter() - t0) * 1000)
        rows.append({"model": name, "seeds": len(m["estimators"]), "median_ms": np.median(times), "p95_ms": np.percentile(times, 95)})
    r = pd.DataFrame(rows).sort_values("median_ms").round(2)
    r.to_csv(OUT / "latency.csv", index=False)
    print(r.to_string(index=False))


def psi(ref: np.ndarray, new: np.ndarray) -> float:
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, 11)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    a = np.clip(np.histogram(ref, edges)[0] / len(ref), 1e-4, None)
    c = np.clip(np.histogram(new, edges)[0] / len(new), 1e-4, None)
    return float(((c - a) * np.log(c / a)).sum())


def drift() -> None:
    t = pd.read_parquet(OUT / "test_preds.parquet")
    g = t.groupby(t["date"].dt.year)
    r = pd.DataFrame({"rain_frequency": g["y"].mean()})
    for name, col in (("stack", "stack_cal"), ("lightgbm", "lightgbm_cal"), ("climatology", "climatology")):
        r["brier_" + name] = g.apply(lambda d, col=col: ((d[col] - d["y"]) ** 2).mean())
        r["bias_" + name] = g[col].mean() - g["y"].mean()
    r.round(5).to_csv(OUT / "drift_years.csv", index_label="year")
    print(r.round(4).to_string())
    f = pd.read_parquet(DATA_PROCESSED / "features_v2.parquet")
    ref, new = f[f["date"] <= "2014-12-31"], f[(f["date"] >= "2015-01-01") & (f["date"] <= "2024-12-31")]
    cols = [c for c in f.columns if c.startswith(("r_", "e_", "p_", "g_", "s_", "c_"))]
    rows = [{"feature": c, "psi": psi(ref[c].dropna().to_numpy(float), new[c].dropna().to_numpy(float))} for c in cols]
    d = pd.DataFrame(rows).sort_values("psi", ascending=False).round(4)
    d.to_csv(OUT / "drift_features.csv", index=False)
    print(len(d), "features; PSI > 0.1:", int((d.psi > 0.1).sum()), "; > 0.25:", int((d.psi > 0.25).sum()))
    print(d.head(5).to_string(index=False))


def main() -> int:
    b = joblib.load(ROOT / "models" / "live" / "h1.joblib")
    export_onnx(b)
    latency(b)
    drift()
    return 0


if __name__ == "__main__":
    sys.exit(main())
