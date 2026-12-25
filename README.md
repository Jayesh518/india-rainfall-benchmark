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

This project addresses all three for **India**, with rain labels from the **India Meteorological Department** at **34 cities**, predictors for 2001–2024 and test years 2015–2024.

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
| **RQ1** | Across 34 forecasting methods (from Markov chains to gradient boosting, sequence models and a graph network), how much do models disagree, and how *calibrated* are they? |
| **RQ2** | With different predictor sources (ERA5, NASA POWER, IMDAA), **does the model ranking survive a change of reanalysis?** |
| **RQ3** | In a stylised reservoir decision problem, how much is each forecast worth? |

---

## Data

Full provenance and attribution in [`data/README.md`](data/README.md).

| ID | Source | Authority | Coverage | Resolution | Role |
|---|---|---|---|---|---|
| **D1** | [Gridded daily rainfall](https://www.imdpune.gov.in/cmpg/Griddata/Rainfall_25_NetCDF.html) | India Meteorological Department | **1901–2024** | 0.25°, 135×129 grid | **The label** — rain-gauge based, the national reference product |
| **D2** | [IMDAA reanalysis](https://rds.ncmrwf.gov.in/datasets) (IndiaWeatherBench copy) | NCMRWF / Ministry of Earth Sciences | 1990–2020, 6-hourly | 1.08° (the 12 km original needs a portal account) | India-specific reanalysis predictors |
| **D3** | [NASA POWER](https://power.larc.nasa.gov/docs/services/api/temporal/daily/) | NASA Langley (MERRA-2) | daily 1981–2024, hourly 2001–2024 | ~0.5° | Reanalysis predictors |
| **D4** | [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) (ERA5) | ECMWF / Copernicus | hourly 2001–2024 | 0.25° | Reanalysis predictors and the live forecast |
| **D5** | ENSO · IOD indices | NOAA PSL | Niño3.4, SOI, DMI monthly | — | Teleconnection context |

**Acquired (Phase 1, closed 2026-12-02):** 34 stations (Port Blair has no IMD gauge data), every source checked against a schema with no gaps in the hourly series. Hourly predictors are cut at the IMD rainfall day (24 h ending 08:30 IST), so no predictor overlaps the day being forecast.

### Which data each part uses

D1 is always the label.

| Part | Predictors |
|---|---|
| Statistical baselines | Rain history and season |
| Main benchmark | Rain history, ERA5 and NASA POWER, 2001–2024 |
| Predictor-source comparison | ERA5, NASA POWER and IMDAA (IMDAA to 2020) |
| Graph network | The same daily channels at all cities |
| Foundation-model probe | ERA5 grid, 5.625°, 2001–2022 |
| Live 5-day forecast | ERA5 for training, Open-Meteo forecast data when live |

### Target definitions

The forecast target is **rain or no rain**: rainfall on day t+1 of at least **2.5 mm**, the IMD "rainy day" standard.
Heavy rain (64.5 mm or more) is reported separately as a detection rate. IMD thresholds are defined in
[`src/indiarain/config.py`](src/indiarain/config.py) and covered by tests.

---

## Methods

| Tier | Built |
|---|---|
| **M0** | Persistence · climatology · Markov chains · HMM · SARIMAX · extreme-value fits (GEV/POT) · Tweedie amount baseline · EMOS-style post-processing of a multi-model ensemble |
| **M1** | Logistic regression · elastic net · LDA/QDA · naive Bayes · k-NN · SVM (linear, RBF) · decision tree · EBM · bagging · random forest · extra trees |
| **M2** | XGBoost · LightGBM · CatBoost · HistGradientBoosting · AdaBoost · MLP · soft vote · stacking |
| **M3** | DLinear · GRU · LSTM · TCN · Transformer |
| **M4** | One graph network (GRU per city with message passing between neighbouring cities) |
| **M5** | Frozen ClimaX encoder probe · masked-day self-supervised pretraining |
| **M6** | LinUCB model selection and alert policy · reservoir environment with tabular value iteration, DQN, PPO and CQL |

**Cross-cutting:** calibration (Platt, isotonic, temperature) · split-conformal prediction · SHAP and permutation importance · Granger tests and PCMCI.

> **On reinforcement learning:** RL is deliberately *not* used for the prediction step. Next-day rain from today's observations is one-shot supervised learning with abundant labels, so "a DQN predicts rainfall" invites an obvious objection. RL is applied where it is genuinely the right tool: **ensemble selection** (which model to trust today, rewarded by a proper scoring rule) and **downstream decision-making**.

### Evaluation

Brier score and Brier skill score, ROC AUC, expected calibration error, Heidke skill score, probability of
detection and false-alarm ratio, with block-bootstrap intervals. Further scores (CSI, equitable threat,
Peirce, Murphy decomposition, maximum calibration error) are implemented and tested in
[`src/indiarain/evaluation/metrics.py`](src/indiarain/evaluation/metrics.py).

Validation is **temporal, never random**: expanding folds with a 30-day purge gap on 2001–2014, then
2015–2024 as test years. Models are compared with paired intervals and a Friedman and Nemenyi
critical-difference analysis. Climatology is the reference for skill.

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
├── conf/                  # protocol.yaml (frozen settings and later additions), split configs
├── data/                  # fetched at runtime, gitignored; README.md holds provenance
├── src/indiarain/
│   ├── config.py          # paths, IMD thresholds, cities
│   ├── data/              # D1-D5 loaders and schema validation
│   ├── features/          # rain history and hourly-window features
│   ├── models/            # baselines and the model list
│   ├── evaluation/        # cross-validation and metrics
│   ├── foundation/        # vendored ClimaX encoder
│   ├── live/              # live 5-day forecast
│   └── serve/             # replay of frozen forecasts
├── scripts/               # numbered pipeline stages
├── tests/                 # metric correctness, schema, no-leakage guards
├── results/               # metrics.csv
├── paper/                 # IEEE-format draft, figures, tables
├── site/                  # comparison website
├── api/                   # FastAPI: website, replay and live forecast
└── dashboard/             # Streamlit dashboard
```

**Stack:** scikit-learn · XGBoost · LightGBM · CatBoost · PyTorch · Optuna · pandera · FastAPI · Streamlit · ONNX (export only)

---

## Quickstart

```bash
git clone https://github.com/Jayesh518/india-rainfall-benchmark.git
cd india-rainfall-benchmark

python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev,boosting,deep,app,explain,tuning]"
```

The pipeline is the numbered files in `scripts/`; each one states its inputs and outputs at the top.
Data is not redistributed, so it has to be fetched first, and the IMDAA copy is downloaded by hand.
The full run has not been tested from a fresh clone.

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
<sub>**Repository:** 184 tracked files · 132 source files · ~12,648 lines of code · 73 commits</sub>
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

Related prior work: [BharatBench](https://github.com/MASLABnitrkl/BharatBench) (Choudhury, Panda & Mukherjee, NIT Rourkela — [arXiv:2405.07534](https://arxiv.org/abs/2405.07534)) and [IndiaWeatherBench](https://github.com/tung-nd/IndiaWeatherBench) (Nguyen et al., UCLA — [arXiv:2509.00653](https://arxiv.org/abs/2509.00653)). The IMDAA data used here is the IndiaWeatherBench copy.

<!-- AUTO:UPDATED:START -->
<sub>Auto-generated sections last updated **2026-12-25 14:25 UTC** from commit [`5a092c4`](../../commit/5a092c4) by `scripts/update_readme.py`.</sub>
<!-- AUTO:UPDATED:END -->
