# Data provenance

No data is committed to this repository. Every file below is fetched by a
script in `scripts/` and lands in `data/raw/`, which is gitignored.

Record the download date, row count and md5 for each file as you acquire it,
so results stay reproducible.

| ID | Dataset | Authority | Coverage | Resolution | Licence | Fetched by |
|----|---------|-----------|----------|------------|---------|------------|
| D1 | Gridded daily rainfall | India Meteorological Department, Pune | 1901-2024 | 0.25 deg, 135x129 grid | IMD terms; cite IMD | `01_fetch_d1_imd.py` |
| D2 | IMDAA regional reanalysis (IndiaWeatherBench copy) | NCMRWF, Ministry of Earth Sciences | 1990-2020, 6-hourly | 1.08 deg (32x32) | **CC BY-NC-SA 4.0** | hand-downloaded; `15_extract_d2.py` |
| D3 | POWER daily point | NASA Langley (MERRA-2) | 1981-2024 | ~0.5 deg | NASA open data | `03_fetch_d3_power.py` |
| D3H | POWER hourly point (UTC) | NASA Langley (MERRA-2) | 2001-2024 | ~0.5 deg | NASA open data | `19_fetch_power_hourly.py` |
| D4H | ERA5 hourly (UTC) | ECMWF / Copernicus via Open-Meteo | 2001-2024 | 0.25 deg | Free non-commercial; CC BY (C3S) | `23_fetch_d4_hourly.py` |
| D4 | ERA5 daily (superseded by D4H) | ECMWF / Copernicus via Open-Meteo | 1981-2024, 9 stations | 0.25 deg | as D4H | `04_fetch_d4_era5.py` |
| D5 | ENSO / IOD / MJO indices | NOAA PSL | Nino3.4 1948-, SOI 1951-, DMI 1870-, OMI 1991- | n/a | Public domain | `05_fetch_d5_indices.py` |

## Required attribution

- **D1** - India Meteorological Department, Pune. High-resolution (0.25 deg)
  long-period (1901-2024) daily gridded rainfall over India.
- **D2** - IMDAA reanalysis, NCMRWF, Ministry of Earth Sciences, Government of
  India, produced under the National Monsoon Mission with the UK Met Office
  and IMD. **Non-commercial use only; share-alike.**
- **D3** - NASA Langley Research Center POWER Project.
- **D4** - Zippenfenig, P. (2023). Open-Meteo.com Weather API.
  DOI 10.5281/ZENODO.7970649. Plus: "Generated using Copernicus Climate
  Change Service information."

- **D3H** - NASA Langley Research Center POWER Project (hourly).
- **D4H** - as D4 (Open-Meteo, Copernicus).

## Label convention

The target is built from **D1 only**, so every experiment shares one ground
truth. A "rainy day" is >= 2.5 mm, the IMD standard -- not the 1.0 mm
Australian convention used by much of the rainfall-ML literature. See
`src/indiarain/config.py`.

## Acquisition status and deviations (Phase 1 closed 2026-12-02)

Machine-readable record: [`manifest.json`](manifest.json) (source, licence,
fetch time, size and md5 of every file, and a `verified` flag). Every source is
checked by `scripts/28_validate_sources.py` against the schemas in
`src/indiarain/data/schema.py` (physical ranges that catch unit mix-ups and
fill values, unique keys, and the full hour count for hourly sources).

| Source | Stations | Period | Missing | Validation |
|---|---|---|---|---|
| D1 IMD rainfall | 34 | 1901-2024 | 0% | pass |
| D2 IMDAA 6-hourly | 34 | 1990-2020 | 0% | pass |
| D3 POWER daily | 34 | 1981-2024 | 0.7% | pass |
| D3H POWER hourly | 34 | 2001-2024, every hour | 0% | pass |
| D4H ERA5 hourly | 34 | 2001-2024, every hour | 0% | pass |
| D5 indices | global | Nino3.4/SOI/DMI monthly, OMI daily from 1991 | n/a | pass |

- **D2 is the 1.08 deg IndiaWeatherBench copy, not the 12 km IMDAA of the
  plan.** The owner downloaded it by hand (Kaggle). Licence CC BY-NC-SA 4.0
  as stated by the owner; no licence file ships with the copy, so the manifest
  entry stays `verified: false`. IMDAA data, raw or derived, is never
  redistributed from this repository. APCP: only the 06/12/18 UTC stamps of
  the previous day are used, because the meaning of the 00 UTC stamp is not
  documented and could fall inside the target window.
- **ERA5 is hourly from 2001, not daily from 1981.** Open-Meteo's daily
  quota stopped the daily fetch at 9 stations. Hourly data for all 34 stations
  replaced it: it can be cut at the IMD day boundary, which adds more skill
  than any daily product (Phase 6 ablation). The Copernicus CDS route
  (`26_fetch_d4_cds.py`) was set up as a backup but its queue never delivered
  and it was not needed.
- **Time stamps.** POWER hourly stamps mark the START of the hour; ERA5
  (Open-Meteo) precipitation is the sum of the PRECEDING hour. Both are cut to
  the IMD day with windows ending 02 UTC, verified by boundary leak checks
  (stages 22 and 27).
- **Day alignment (verified).** The IMD rainfall day is the 24 h ending 08:30
  IST (03:00 UTC). Calendar-day predictors overlap the next target window by
  about 16 h, so daily products are lagged one day; hourly and 6-hourly
  products are cut at 03 UTC instead.
- **Port Blair is dropped.** The IMD gauge grid has no valid data over the
  Andaman Islands, so the station has no label. Stations are matched to the
  nearest grid cell that has data and are rejected beyond 40 km; the accepted
  cell and distance for each station are in the manifest.
- **MJO index changed.** The plan named the BoM RMM index, but bom.gov.au
  blocks automated downloads. The NOAA PSL OMI index is used instead; it starts
  in 1991, so MJO values are missing for 1979-1990.
- **Units are kept native.** POWER pressure is kPa and wind m/s; ERA5 pressure
  is hPa and wind km/h; IMDAA is SI (K, Pa). Harmonisation happens in feature
  engineering.
- **Unstable labels.** Four stations (Pune, Shillong, Coimbatore, Leh) show
  multi-year level shifts in the IMD grid that are not weather; results are
  reported with and without them.
