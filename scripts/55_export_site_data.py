"""Stage 55: export the frozen results as small JSON files for the comparison website (site/data).

Reads reports/results (never recomputes a model). Writes models, pairwise paired gains between the
featured models (year-month block bootstrap, same as stage 39), station skill, source ablation,
calibration curves, explanations, decision-value tables and a 2020 replay slice (34 stations x 366
days x 11 forecasts) for the "pick a city and a day" view.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from indiarain.config import ROOT, STATIONS
from indiarain.evaluation import cv

RES = ROOT / "reports" / "results"
OUT = ROOT / "site" / "data"

# model key -> (family, display name, one-line plain-English description)
META = {
    "stack": ("ensemble", "Stack", "A referee model that learns how much to trust each of the others."),
    "lightgbm": ("boosting", "LightGBM", "Thousands of tiny decision trees, each fixing the last one's mistakes."),
    "vote_gbm": ("ensemble", "GBM vote", "Plain average of the boosted-tree models."),
    "catboost": ("boosting", "CatBoost", "Boosted trees built to be steady on small categories."),
    "hist_gb": ("boosting", "HistGB", "scikit-learn's histogram boosting."),
    "xgboost": ("boosting", "XGBoost", "The classic boosted-tree workhorse."),
    "mlp": ("neural", "MLP", "A small neural network on the same table."),
    "ebm": ("glassbox", "EBM", "A boosted model you can read: one curve per feature."),
    "rf": ("forest", "Random forest", "Hundreds of independent trees voting."),
    "extra_trees": ("forest", "Extra trees", "A forest with extra randomness."),
    "bagging": ("forest", "Bagging", "Trees trained on shuffled copies of the data."),
    "svm_rbf": ("kernel", "SVM (RBF)", "Draws curved boundaries between wet and dry days."),
    "logistic_l2": ("linear", "Logistic", "One weighted sum of the inputs. Simple and fast."),
    "elasticnet": ("linear", "Elastic net", "Logistic regression that drops useless inputs."),
    "adaboost": ("boosting", "AdaBoost", "Shallow trees that re-weight the days they got wrong."),
    "knn": ("instance", "k-NN", "Looks up the most similar past days."),
    "lda": ("probabilistic", "LDA", "Fits one bell-shaped cloud per class, with a shared shape."),
    "qda": ("probabilistic", "QDA", "Like LDA, but each class gets its own shape."),
    "gnb": ("probabilistic", "Naive Bayes", "Treats every input as independent evidence."),
    "logistic_l1": ("linear", "Logistic (L1)", "Logistic regression that sets weak inputs to zero."),
    "svm_linear": ("kernel", "SVM (linear)", "One straight boundary with the widest margin."),
    "tree": ("forest", "Decision tree", "A single chain of yes/no questions."),
    "sarimax": ("baseline", "SARIMAX", "A classic time-series model with weather inputs."),
    "markov1": ("baseline", "Markov chain", "Tomorrow depends only on whether today was wet."),
    "logistic_history": ("baseline", "Rain-history logistic", "Season plus the last few wet/dry days."),
    "climatology_doy": ("baseline", "Climatology", "Same answer for every year: the average for that date."),
    "persistence": ("baseline", "Persistence", "Tomorrow = today."),
    "gru_graph_gnn": ("deep", "Graph model", "A GRU per city, then cities share information with their neighbours."),
    "gru_no_graph": ("deep", "GRU, no graph", "Same as the graph model but cities cannot talk."),
    "transformer": ("deep", "Transformer", "Attention over the last 30 days."),
    "lstm": ("deep", "LSTM", "Memory cells over the last 30 days."),
    "gru": ("deep", "GRU", "Lighter recurrent network over 30 days."),
    "tcn": ("deep", "TCN", "Dilated convolutions over 30 days."),
    "dlinear": ("deep", "DLinear", "A linear map on the 30-day window."),
}
FEATURED = ["stack", "lightgbm", "catboost", "xgboost", "mlp", "ebm", "rf", "logistic_l2", "adaboost", "markov1",
            "climatology_doy", "persistence", "gru_graph_gnn", "gru_no_graph", "transformer", "lstm"]
REPLAY = ["stack", "lightgbm", "catboost", "xgboost", "rf", "mlp", "logistic_l2", "gru_graph_gnn", "transformer",
          "markov1", "climatology_doy"]


def dump(name: str, obj) -> None:
    text = json.dumps(obj, separators=(",", ":"), default=float).replace("NaN", "null")  # JSON has no NaN
    (OUT / name).write_text(text, encoding="utf-8")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    t = pd.read_parquet(RES / "test_preds.parquet")
    seq = pd.read_parquet(RES / "test_preds_seq.parquet").drop(columns=["y", "y_mm"])
    gr = pd.read_parquet(RES / "test_preds_graph.parquet").drop(columns=["y", "y_mm"])
    t = t.merge(seq, on=["station", "date"], how="inner").merge(gr, on=["station", "date"], how="inner")
    t = t.rename(columns={"g_graph_cal": "gru_graph_gnn_cal", "g_nograph_cal": "gru_no_graph_cal"})
    for m in ("markov1", "climatology_doy", "persistence"):
        if m not in t and m == "climatology_doy":
            t[m] = t["climatology"]
    ref, y = t["climatology"].to_numpy(), t["y"].to_numpy()

    def prob(m: str) -> np.ndarray:
        col = m + "_cal" if m + "_cal" in t else m
        return np.clip(t[col].to_numpy(), cv.EPS, 1 - cv.EPS)

    blocks = cv.block_ids(t["date"])
    models = []
    for m in META:
        try:
            p = prob(m)
        except KeyError:
            continue
        s = cv.score(y, p, ref)
        g, lo, hi = cv.block_bootstrap(blocks, (p - y) ** 2, (ref - y) ** 2)
        fam, name, blurb = META[m]
        models.append({"key": m, "family": fam, "name": name, "blurb": blurb, "brier": s["brier"], "bss": s["bss"],
                       "bss_lo": 1 - (s["brier"] / (s["brier"] + lo)), "bss_hi": 1 - (s["brier"] / (s["brier"] + hi)),
                       "auc": s["auc"], "ece": s["ece"], "hss": s["hss"], "pod": s["pod"], "far": s["far"],
                       "featured": m in FEATURED})
    models.sort(key=lambda r: r["brier"])
    dump("models.json", {"n_test_days": len(t), "climatology_brier": float(np.mean((ref - y) ** 2)), "models": models})

    pairs = {}
    for a in FEATURED:
        for b in FEATURED:
            if a >= b:
                continue
            try:
                pa, pb = prob(a), prob(b)
            except KeyError:
                continue
            g, lo, hi = cv.block_bootstrap(blocks, (pa - y) ** 2, (pb - y) ** 2, draws=500)
            pairs[f"{a}|{b}"] = [round(g, 5), round(lo, 5), round(hi, 5)]
    dump("pairs.json", pairs)

    by = pd.read_csv(RES / "test_by_station.csv")
    stations = []
    for s in STATIONS:
        if s.name not in set(by["station"]):
            continue  # no IMD labels in the test years
        r = by[by["station"] == s.name].set_index("model")
        stations.append({"name": s.name, "lat": s.lat, "lon": s.lon, "zone": s.zone,
                         "bss_lightgbm": float(r.loc["lightgbm_cal", "bss"]), "bss_logistic": float(r.loc["logistic_l2_cal", "bss"]),
                         "brier_lightgbm": float(r.loc["lightgbm_cal", "brier"]), "brier_clim": float(r.loc["lightgbm_cal", "brier_clim"]),
                         "wet_rate": float(t.loc[t["station"] == s.name, "y"].mean())})
    dump("stations.json", stations)

    ab = pd.read_csv(RES / "test_ablation.csv")
    dump("ablation.json", ab.round(5).to_dict("records"))
    rc = pd.read_csv(RES / "reliability_curves.csv")
    dump("reliability.json", rc.round(4).to_dict("records"))
    dump("calibration.json", {"methods": pd.read_csv(RES / "calibration_methods.csv").round(5).to_dict("records"),
                              "subgroups": pd.read_csv(RES / "calibration_subgroups.csv").round(4).to_dict("records"),
                              "conformal": pd.read_csv(RES / "conformal_coverage.csv").round(4).to_dict("records")})
    sh = pd.read_csv(RES / "shap_families.csv").round(5).to_dict("records")
    top = pd.read_csv(RES / "shap_features.csv").head(12).round(4).to_dict("records")
    dump("explain.json", {"families": sh, "top_features": top,
                          "agreement": pd.read_csv(RES / "attribution_agreement.csv").round(3).to_dict("records")})
    dump("decisions.json", {"reservoir": pd.read_csv(RES / "reservoir_value.csv").round(4).to_dict("records"),
                            "alert": pd.read_csv(RES / "rl_alert.csv").round(5).to_dict("records"),
                            "ensemble": pd.read_csv(RES / "rl_ensemble.csv").round(5).to_dict("records")})
    dump("stability.json", {"tau": pd.read_csv(RES / "ranking_stability_tau.csv").to_dict("records"),
                            "rank": pd.read_csv(RES / "ranking_stability.csv").round(5).to_dict("records")})
    dump("granger.json", pd.read_csv(RES / "granger_indices.csv").round(5).to_dict("records"))

    # replay slice: 2020, 34 stations, probabilities in permille
    r20 = t[(t["date"] >= "2020-01-01") & (t["date"] <= "2020-12-31")].sort_values(["station", "date"])
    days = sorted(r20["date"].dt.strftime("%Y-%m-%d").unique())
    replay = {"models": REPLAY, "names": [META[m][1] for m in REPLAY], "days": days, "stations": {}}
    for st, g in r20.groupby("station"):
        g = g.set_index(g["date"].dt.strftime("%Y-%m-%d")).reindex(days)
        replay["stations"][st] = {
            "y": g["y"].fillna(-1).astype(int).tolist(), "mm": g["y_mm"].fillna(0).round(1).tolist(),
            "p": [[round(float(v) * 1000) if v == v else -1 for v in (g[m + "_cal"] if m + "_cal" in g else g[m])]
                  for m in REPLAY]}
    dump("replay.json", replay)

    # ---- "why this value": per-city track record, reliability of the headline model, per-day drivers ----
    city = {}
    for st, g in t.groupby("station"):
        yy, rr = g["y"].to_numpy(), g["climatology"].to_numpy()
        base = np.mean((rr - yy) ** 2)
        city[st] = {m: round(float(1 - np.mean((np.clip(g[m + "_cal"] if m + "_cal" in g else g[m], cv.EPS, 1 - cv.EPS) - yy) ** 2) / base), 4)
                    for m in REPLAY}
        city[st]["_wet_rate"] = round(float(yy.mean()), 4)
    head = prob("stack")
    bins = np.clip((head * 10).astype(int), 0, 9)
    rel = [{"lo": b / 10, "hi": (b + 1) / 10, "n": int((bins == b).sum()), "wet": round(float(y[bins == b].mean()), 4) if (bins == b).any() else None}
           for b in range(10)]
    dump("why.json", {"city": city, "stack_reliability": rel, "headline": "stack"})

    import json as _json

    from indiarain.config import DATA_PROCESSED
    from indiarain.features.sets import feature_set
    from indiarain.models import zoo

    fdf = pd.read_parquet(DATA_PROCESSED / "features_v2.parquet")
    fdf = fdf[fdf["y"].notna()].reset_index(drop=True)
    feats = feature_set("R+ERA5+POWER", list(fdf.columns))
    tuned = _json.loads((RES / "tuned_params.json").read_text())["lightgbm"]
    tr = fdf["date"] <= "2014-12-01"
    lg = zoo.make("lightgbm", tuned, 0).fit(fdf.loc[tr, feats].to_numpy(np.float32), fdf.loc[tr, "y"].to_numpy())
    r20f = fdf[(fdf["date"] >= "2020-01-01") & (fdf["date"] <= "2020-12-31")].sort_values(["station", "date"]).reset_index(drop=True)
    contrib = lg.booster_.predict(r20f[feats].to_numpy(np.float32), pred_contrib=True)[:, :-1]
    drivers = {"features": feats, "stations": {}}
    for st, idx in r20f.groupby("station").indices.items():
        dmap = {d: i for i, d in enumerate(r20f.loc[idx, "date"].dt.strftime("%Y-%m-%d"))}
        out = []
        for d in days:
            if d not in dmap:
                out.append([])
                continue
            c = contrib[idx[dmap[d]]]
            top = np.argsort(-np.abs(c))[:4]
            out.append([[int(j), round(c[j] * 100)] for j in top])
        drivers["stations"][st] = out
    dump("drivers.json", drivers)
    print("wrote", sorted(p.name for p in OUT.iterdir()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
