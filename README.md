# India Rainfall Benchmark

**Next-day rainfall prediction over India — benchmarking skill, calibration and decision value across model families.**

[![CI](https://github.com/Jayesh518/india-rainfall-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/Jayesh518/india-rainfall-benchmark/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![Data](https://img.shields.io/badge/data-IMD%20%7C%20IMDAA%20%7C%20NASA%20POWER-success)](data/README.md)
[![License](https://img.shields.io/badge/code-MIT-green)](LICENSE)

<!-- AUTO:STATUS:START -->
**Phase:** complete · **Roadmap:** 18 / 18 phases complete (100%)

`████████████████████` 100%
<!-- AUTO:STATUS:END -->

---

## The problem

Published rainfall-ML studies tend to share three weaknesses:

1. **Accuracy on an imbalanced target.** When ~80% of days are dry, a model that always answers "no rain" scores 80%. Many reported figures sit at or below that floor — and the papers cannot tell, because they report no skill score.
2. **Calibration goes unchecked.** A forecast of "70% chance of rain" is only useful if it rains on roughly 70% of such days. Almost nobody verifies this.
3. **The predictor dataset is treated as neutral.** Rankings are published as properties of models, when they may be properties of whichever reanalysis the authors happened to use.

This project addresses all three on **Indian data only**, using **official Government of India sources**, across **46 years** and **35 stations**.

A concrete illustration, from [`tests/test_metrics.py`](tests/test_metrics.py) — a forecaster that *never* predicts rain, on a dataset with 20% rainy days:

| Metric | Score |
|---|---|
| Accuracy | **0.80** |
| Probability of Detection | 0.00 |
| Critical Success Index | 0.00 |
| Heidke Skill Score | 0.00 |
| Equitable Threat Score | 0.00 |

That gap is what this benchmark is built to measure. It is asserted as a unit test, not left as a claim.

## Research questions

| | Question |
|---|---|
| **RQ1** | Across ~40 methods (Markov chains → gradient boosting → transformers → graph networks → weather foundation models), how much do models disagree in *probability*, in *which* days they miss, and in how *calibrated* they are? Does the accuracy winner also win on calibration? |
| **RQ2** | Run one identical pipeline over three independent predictor sources. **Does the model ranking survive a change of reanalysis?** If not, published leaderboards are partly an artefact of predictor choice. |
| **RQ3** | In a downstream reservoir/irrigation decision environment, which forecast produces the best *outcome* — the most accurate model, or the best-calibrated one? |

RQ2 comes nearly free: the multi-source stack has to exist anyway, because the foundation models cannot consume the same inputs as the tabular models (see [E7](#data-routing)).

---

## Data

All sources are India-specific and authoritative. Combined span: **1901–2025**. Full provenance and attribution in [`data/README.md`](data/README.md).

| ID | Source | Authority | Coverage | Resolution | Role |
|---|---|---|---|---|---|
| **D1** | [Gridded daily rainfall](https://www.imdpune.gov.in/cmpg/Griddata/Rainfall_25_NetCDF.html) | India Meteorological Department | **1901–2024** | 0.25°, 135×129 grid | **The label** — rain-gauge based, the national reference product |
| **D2** | [IMDAA reanalysis](https://rds.ncmrwf.gov.in/datasets) (IndiaWeatherBench copy) | NCMRWF / Ministry of Earth Sciences | 1990–2020, 6-hourly | 1.08° (the 12 km original needs a portal account) | India-specific reanalysis predictors |
| **D3** | [NASA POWER](https://power.larc.nasa.gov/docs/services/api/temporal/daily/) | NASA Langley (MERRA-2) | daily 1981–2024, hourly 2001–2024 | ~0.5° | Near-real-time predictors; the only source that reaches today |
| **D4** | [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) (ERA5) | ECMWF / Copernicus | hourly 2001–2024 | 0.25° | Live serving + third predictor source |
| **D5** | ENSO · IOD · MJO indices | NOAA PSL | Niño3.4, SOI, DMI monthly; OMI daily from 1991 | — | Teleconnection context |

**Acquired (Phase 1, closed 2026-12-02):** 34 stations (Port Blair has no IMD gauge data), every source checked against a schema with no gaps in the hourly series. Hourly predictors are cut at the IMD rainfall day (24 h ending 08:30 IST), so no predictor overlaps the day being forecast.

### Data routing

Each experiment draws from the source that is *correct* for it. **D1 is always the label**, so every result is comparable.

| Experiment | Predictors | Why this source |
|---|---|---|
| **E0** Baselines (Markov chain, HMM, extreme value theory) | D1 only | Needs rainfall alone — uses the full 124-year record, so climatology and return levels are stable |
| **E1** Main benchmark | D2 + D5 | Richest India-specific predictor set |
| **E2** **Source ablation (RQ2)** | D2 vs D3 vs D4 | Identical pipeline, three sources |
| **E3** Operational model | D3 + D4 | IMDAA stops at 2020 and can never serve live |
| **E5** Nowcasting (ConvLSTM, SmaAt-UNet) | D1 grid | These consume the rainfall *field*, not station points |
| **E6** Graph networks | D2 at nodes | Needs simultaneous multi-site fields |
| **E7** Weather foundation models | **D4 (ERA5)** | Prithvi-WxC / ClimaX / Aurora are pretrained on ERA5 and MERRA-2 — they *cannot* take IMDAA without regridding. **This is what forces the multi-source design.** |

### Target definitions

Following **IMD conventions**, not the Australian ones common in the literature:

- **Binary** — rain if rainfall(t+1) ≥ **2.5 mm** (the IMD "rainy day" standard); 1.0 mm also reported for comparability
- **Regression** — `rainfall_mm(t+1)`, log1p or Tweedie (zero-inflated, heavy-tailed)
- **Ordinal** — IMD's six official intensity categories: No rain · Light · Moderate · Heavy · Very heavy · Extremely heavy
- **Extreme** — ≥ 64.5 mm (~1–2% positives)

Encoded once in [`src/indiarain/config.py`](src/indiarain/config.py) and verified by parametrised tests.

---

## Methods

| Tier | Family |
|---|---|
| **M0** | Persistence · climatology · **Markov chains** · HMM · ARIMA/SARIMA · **extreme value theory (GEV/POT)** · Tweedie GLM · **EMOS** |
| **M1** | Logistic regression · LDA/QDA · k-NN · SVM · Gaussian process · decision tree · **EBM** · random forest · extra trees |
| **M2** | **XGBoost · LightGBM · CatBoost** · **NGBoost** · TabNet · FT-Transformer · **TabPFN-v2** · stacking |
| **M3** | 1D-CNN · TCN · LSTM/GRU · N-BEATS · **TFT** · PatchTST · iTransformer · **DLinear** · Mamba · zero-shot **Chronos / TimesFM / TabPFN-TS** |
| **M4** | ConvLSTM · U-Net · **SmaAt-UNet** · diffusion · GCN/GAT/**STGCN**/Graph-WaveNet · **GraphCast-style mesh** |
| **M5** | **Prithvi-WxC** (frozen encoder + probe) · ClimaX · Aurora · self-supervised pretraining · distillation |
| **M6** | **RL:** adaptive ensemble selection (LinUCB → DQN → PPO → offline CQL) · cost-sensitive alert policy · reservoir decision environment |

**Cross-cutting:** calibration (Platt, isotonic, temperature) · **conformal prediction** · deep ensembles · SHAP/ALE · **PCMCI causal discovery** · AutoGluon as an honesty check.

> **On reinforcement learning:** RL is deliberately *not* used for the prediction step. Next-day rain from today's observations is one-shot supervised learning with abundant labels, so "a DQN predicts rainfall" invites an obvious objection. RL is applied where it is genuinely the right tool: **ensemble selection** (which model to trust today, rewarded by a proper scoring rule) and **downstream decision-making**.

### Evaluation

Meteorological verification scores alongside ML ones — **POD, FAR, CSI, Heidke Skill Score, Equitable Threat Score, Peirce Skill Score, Brier Skill Score**, Murphy's Brier decomposition — plus PR-AUC, ECE and MCE. Implemented and tested in [`src/indiarain/evaluation/metrics.py`](src/indiarain/evaluation/metrics.py).

Validation is **temporal, never random** — a random split on a time series trains on 2016 to predict 2012. Blocked/expanding CV with a ≥30-day purge gap, leave-one-station-out, leave-one-climate-zone-out, and **Friedman → Nemenyi → critical-difference diagrams** for significance. No claim of "A beats B" from a single number.

Three baselines accompany every experiment so no result floats without a floor: **always-dry**, **persistence** (tomorrow = today), and **climatology** (per-station, per-month base rate).

---

## Results

<!-- AUTO:RESULTS:START -->
| MODEL | PREDICTOR SOURCE | BSS VS CLIM | ROC AUC | BRIER | ECE | HSS | CSI |
|---|---|---|---|---|---|---|---|
| stack | rain history + ERA5 + POWER (21 UTC cut-off) | 0.178 | 0.901 | 0.098 | 0.004 | 0.556 | 0.485 |
| lightgbm | rain history + ERA5 + POWER (21 UTC cut-off) | 0.177 | 0.901 | 0.098 | 0.003 | 0.555 | 0.484 |
| vote_gbm | rain history + ERA5 + POWER (21 UTC cut-off) | 0.177 | 0.901 | 0.098 | 0.003 | 0.556 | 0.486 |
| catboost | rain history + ERA5 + POWER (21 UTC cut-off) | 0.176 | 0.900 | 0.098 | 0.003 | 0.556 | 0.484 |
| hist_gb | rain history + ERA5 + POWER (21 UTC cut-off) | 0.175 | 0.900 | 0.098 | 0.004 | 0.555 | 0.481 |
| xgboost | rain history + ERA5 + POWER (21 UTC cut-off) | 0.175 | 0.900 | 0.098 | 0.003 | 0.554 | 0.482 |
| gru_graph_gnn | 30-day windows of the same channels | 0.173 | 0.899 | 0.098 | 0.003 | — | — |
| mlp | rain history + ERA5 + POWER (21 UTC cut-off) | 0.167 | 0.898 | 0.099 | 0.011 | 0.549 | 0.478 |
| gru_no_graph | 30-day windows of the same channels | 0.163 | 0.896 | 0.100 | 0.004 | — | — |
| ebm | rain history + ERA5 + POWER (21 UTC cut-off) | 0.162 | 0.897 | 0.100 | 0.003 | 0.545 | 0.470 |
| rf | rain history + ERA5 + POWER (21 UTC cut-off) | 0.162 | 0.896 | 0.100 | 0.003 | 0.546 | 0.474 |
| transformer | 30-day windows of the same channels | 0.161 | 0.896 | 0.100 | 0.004 | — | — |
| lstm | 30-day windows of the same channels | 0.160 | 0.896 | 0.100 | 0.004 | — | — |
| gru | 30-day windows of the same channels | 0.159 | 0.895 | 0.100 | 0.004 | — | — |
| bagging | rain history + ERA5 + POWER (21 UTC cut-off) | 0.156 | 0.895 | 0.101 | 0.004 | 0.545 | 0.475 |

_Top 15 of 31 runs, ranked by BSS VS CLIM. Generated from `results/metrics.csv` — never hand-edited._
<!-- AUTO:RESULTS:END -->

---

## Research paper

**[Next-Day Rainfall Occurrence at 34 Indian Cities: A Leakage-Controlled Benchmark of 34 Forecasting Methods](paper/main.pdf)**
(IEEE conference format, 8 pages; draft, not peer reviewed). Source: [`paper/main.tex`](paper/main.tex).
Figures and tables are generated from the result files by [`paper/make_assets.py`](paper/make_assets.py).

<p>
<a href="paper/preview/page1.png"><img src="paper/preview/page1.png" width="24%" alt="Paper page 1"></a>
<a href="paper/preview/page2.png"><img src="paper/preview/page2.png" width="24%" alt="Paper page 2"></a>
<a href="paper/preview/page3.png"><img src="paper/preview/page3.png" width="24%" alt="Paper page 3"></a>
<a href="paper/preview/page4.png"><img src="paper/preview/page4.png" width="24%" alt="Paper page 4"></a>
<a href="paper/preview/page5.png"><img src="paper/preview/page5.png" width="24%" alt="Paper page 5"></a>
<a href="paper/preview/page6.png"><img src="paper/preview/page6.png" width="24%" alt="Paper page 6"></a>
<a href="paper/preview/page7.png"><img src="paper/preview/page7.png" width="24%" alt="Paper page 7"></a>
<a href="paper/preview/page8.png"><img src="paper/preview/page8.png" width="24%" alt="Paper page 8"></a>
</p>

```bash
python paper/make_assets.py          # rebuild figures and tables (needs the local result files)
cd paper && tectonic main.tex        # or any LaTeX install with IEEEtran
```

## Interactive website

`site/` is a dependency-free HTML/CSS/JS comparison of the models on the frozen test years: model race,
head-to-head verdicts, city skill map, predictor-source ablation, calibration, a day-by-day replay with
the reasons for the headline value, a live five-day panel, a scroll-guided tour of the method, a model
explorer, a page for each of the 11 model families, and a light and dark theme. It is not deployed.

```bash
uvicorn api.main:app        # website + API at http://127.0.0.1:8000
```

Its data is exported from the result files by `scripts/55_export_site_data.py`.

## Live 5-day forecast (Phase 16)

A separate benchmark that uses only inputs a free weather API can supply at forecast time (no IMD gauge
history), for horizons of 1 to 5 days, so that it can run live. The protocol is in `conf/protocol.yaml`;
scripts `56`-`61`. Run the site with `uvicorn api.main:app` and open http://127.0.0.1:8000.

Test years 2015-2024, Brier score (lower is better):

| Model | Day 1 | Day 2 | Day 3 | Day 4 | Day 5 |
|---|---|---|---|---|---|
| LightGBM | 0.1031 | 0.1123 | 0.1159 | 0.1174 | 0.1180 |
| Stack | 0.1032 | 0.1125 | 0.1161 | 0.1175 | 0.1181 |
| Logistic regression | 0.1068 | 0.1147 | 0.1177 | 0.1186 | 0.1189 |
| Climatology | 0.1191 | 0.1191 | 0.1191 | 0.1191 | 0.1191 |

Seven further learners (extra trees, EBM, SVM, elastic net, AdaBoost, LDA, k-NN) were run for days 1, 3
and 5. None beat LightGBM; the best was extra trees (0.1049, 0.1164, 0.1183). The live panel serves the
first model set.

Skill over climatology is small beyond day 2. On 2023-2024, feeding the saved models
archived forecast-model data instead of ERA5 changed day-1 LightGBM Brier very little
(0.1033 both ways).
Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0).

## Foundation-model probe (Phase 12)

Test years 2015-2022, LightGBM, Brier (lower is better): base features 0.09803, plus a 16-component PCA of
the raw ERA5 grid 0.09771, plus frozen ClimaX embeddings over India 0.09775. ClimaX adds nothing over the
PCA control (difference -0.00004, 95% interval -0.00019 to 0.00011). ClimaX was pretrained on climate-model
simulations, so this says nothing about foundation models pretrained on reanalysis.

## Later additions (Phase 17, post hoc)

Run after the test scores had been seen; settings were written into `conf/protocol.yaml` first
(scripts `62`-`66`).

| Item | Result |
|---|---|
| EMOS-style post-processing (mean and spread of 8 models) | Brier 0.0983, behind the stack (0.0979). A multi-model ensemble, not a weather ensemble |
| Reservoir agents, LightGBM forecasts, reward per day | tabular 0.151, PPO 0.148, CQL 0.135, DQN 0.122. PPO did about as well with no forecast (0.147) |
| Self-supervised pretraining of the Transformer | No gain with all labels (0.1005 vs 0.1004); with 10% of labels 0.1105 vs 0.1122 |
| PCMCI, climate indices to monsoon-zone rainfall | No link from any index at FDR 0.01; the earlier Granger result is not corroborated |
| ONNX export (day-1 LightGBM) | Matches the Python model to within 2e-7 |
| Latency per forecast, day-1 models | under 4 ms for most; HistGB 20 ms; random forest 178 ms |
| Drift, 2015-2024 vs 2001-2014 | All 118 features have PSI below 0.1 |

## Repository structure

```
india-rainfall-benchmark/
├── conf/                  # Hydra configs: data, model, experiment, split
├── data/                  # fetched at runtime, gitignored; README.md holds provenance
├── src/indiarain/
│   ├── config.py          # paths, IMD thresholds and categories, 35 stations
│   ├── data/              # D1-D5 loaders, regridding, schema validation
│   ├── features/          # lags, rolling, physics, monsoon, teleconnections
│   ├── models/            # statistical -> boosting -> sequence -> graph -> foundation
│   ├── evaluation/        # metrics.py: meteorological scores + calibration
│   ├── explain/           # SHAP, ALE, permutation, cross-model attribution
│   ├── viz/               # reliability diagrams, CD diagrams, skill maps
│   └── rl/                # ensemble-selection and reservoir environments
├── scripts/               # numbered pipeline stages
├── tests/                 # metric correctness, schema, no-leakage guards
├── notebooks/             # narrative only, no logic
├── results/               # metrics.csv, predictions, figures
├── api/                   # FastAPI /predict (ONNX, zero training in request path)
└── dashboard/             # Streamlit model-comparison dashboard
```

**Stack:** Hydra · DVC · MLflow · Optuna · pandera · ONNX · FastAPI · Streamlit · Docker

---

## Quickstart

```bash
git clone https://github.com/Jayesh518/india-rainfall-benchmark.git
cd india-rainfall-benchmark

python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
make install

cp .env.example .env     # only D2 (NCMRWF) needs credentials

make data                # fetch D1-D5
make features
make train
make evaluate            # -> results/metrics.csv
make figures
```

Run the tests with `make test`, or `PYTHONPATH=src pytest -q`.

---

## Roadmap

- [x] **0** — Scaffold, metric suite, IMD conventions, CI
- [x] **1** — Data acquisition (D1–D5)
- [x] **2** — Exploratory analysis & monsoon climatology
- [x] **3** — Feature engineering
- [x] **4** — Statistical baselines (M0)
- [x] **5** — Main benchmark (M1 + M2)
- [x] **6** — Predictor-source ablation (RQ2)
- [x] **7** — Calibration & uncertainty quantification
- [x] **8** — Model disagreement analysis
- [x] **9** — Sequence models (M3)
- [x] **10** — Spatiotemporal & graph models (M4)
- [x] **11** — Reinforcement learning (M6)
- [x] **12** — Foundation-model probe (frozen ClimaX encoder; self-supervised pretraining added later, Phase 17)
- [x] **13** — Causal discovery & explainability
- [x] **14** — FastAPI + Streamlit application
- [x] **15** — Paper & write-up (written, not submitted)
- [x] **16** — Live 5-day forecast
- [x] **17** — Left-out items: EMOS-style, deep RL, self-supervised pretraining, PCMCI, ONNX, drift

<!-- AUTO:STATS:START -->
<sub>**Repository:** 184 tracked files · 132 source files · ~12,648 lines of code · 72 commits</sub>
<!-- AUTO:STATS:END -->

---

## Citation

```bibtex
@software{chaudhari_india_rainfall_benchmark,
  author = {Chaudhari, Jayesh},
  title  = {India Rainfall Benchmark: Skill, Calibration and Decision Value
            in Machine Learning for Next-Day Rainfall over India},
  year   = {2026},
  url    = {https://github.com/Jayesh518/india-rainfall-benchmark}
}
```

## Licensing

Code is [MIT](LICENSE). **The data is not** — each source carries its own terms, and
**IMDAA (NCMRWF) is CC BY-NC-SA 4.0: non-commercial, share-alike.**
This repository redistributes **no** source data and no third-party papers — only the
scripts that fetch data. See [`data/README.md`](data/README.md) for required attribution.

## Acknowledgements

Builds on [BharatBench](https://github.com/MASLABnitrkl/BharatBench) (Choudhury, Panda & Mukherjee, NIT Rourkela — [arXiv:2405.07534](https://arxiv.org/abs/2405.07534)) and [IndiaWeatherBench](https://github.com/tung-nd/IndiaWeatherBench) (Nguyen et al., UCLA — [arXiv:2509.00653](https://arxiv.org/abs/2509.00653)), which curated IMDAA for machine learning and established graph-model baselines over India.

<!-- AUTO:UPDATED:START -->
<sub>Auto-generated sections last updated **2026-12-25 14:16 UTC** from commit [`10c59f6`](../../commit/10c59f6) by `scripts/update_readme.py`.</sub>
<!-- AUTO:UPDATED:END -->
