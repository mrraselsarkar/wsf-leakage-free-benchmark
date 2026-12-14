# Wind speed forecasting across time horizons: a leakage-free benchmark

Code, result files and literature-coding files for the paper *Wind Speed Forecasting Across Time
Horizons: A Critical Review and a Leakage-Free Benchmark* (under review).

The benchmark compares reference forecasts and statistical, tree-based, deep learning, decomposition,
zero-shot foundation and NWP-based models. It uses four open 10-minute wind speed datasets at horizons of
10 minutes, 1 hour, 6 hours and 24 hours, under one leakage-free protocol with a separate test period.

## Repository layout

| Path | Content |
|---|---|
| `benchmark/code/` | All scripts: data preparation, models, evaluation, tables, figures, systematic map |
| `benchmark/results/` | Metrics, significance tests, run logs and the numbers quoted in the paper (forecast files not included, see below) |
| `Supplementary_Data/` | Research data of the paper: every benchmark result as CSV files and one workbook with a column dictionary (`README.md`) |
| `bib_sources/` | Systematic search records and screening decisions, the appraisal coding (two blind passes with quotes) and the query responses, with abstracts removed |
| `bib_sources/prisma_protocol/` | Written screening protocol and the horizon coding rule |
| `benchmark/data/` | Archived NWP forecasts (raw responses and processed series) and checksums of all inputs; measurement data are downloaded |
| `figures/`, `tables/` | Empty; filled by the scripts |

## Data

| Dataset | Application | Training and validation / test | Source | Licence |
|---|---|---|---|---|
| Kelmarsh turbine 1 (+ turbines 2-6, direction) | Turbine operation | 2019 / 2020 | Zenodo, doi:10.5281/zenodo.5841834 | CC BY 4.0 |
| SDWPF farm mean (+ six turbine clusters, direction) | Farm dispatch, ramps | Jan-Jul 2021 / Aug-Dec 2021 | figshare, doi:10.6084/m9.figshare.24798654 | CC BY 4.0 |
| NDBC buoy 44025 | Offshore access | Apr-Dec 2024 / 2025 | https://www.ndbc.noaa.gov/station_page.php?station=44025 | US public data |
| NREL NWTC M2, 80 m | Hub-height forecasting, complex terrain | 2024 / 2025 | https://midcdmz.nlr.gov/ (doi:10.5439/1052222) | US public data |
| ECMWF IFS and AIFS archived forecasts (buoy, mast) | NWP inputs | 2024 / 2025 | Open-Meteo Previous Runs API (https://open-meteo.com), included here | CC BY 4.0 |

SDWPF recorded 2020 at a 15-minute interval, so its 10-minute benchmark uses 2021 alone. Its 2020 record and
the buoy's 2023 record enter the month-by-hour climatology and nothing else. Download the raw files into
`benchmark/data/raw/{kelmarsh,sdwpf,ndbc_44025,nrel_m2}/`.

The archived NWP forecasts are part of this repository, because a live web service may change or withdraw an archive.
`benchmark/data/raw/nwp/*.json` are the six API responses, saved with their request URLs on 25 November 2026, and
`benchmark/data/processed/nwp_{ndbc44025,nrelm2}.csv` are the exact series the models of the paper read.
`fetch_nwp.py` rebuilds these CSV files from the shipped responses without a download (it overwrites them). In a
rebuild with pandas 2.3.3 every wind speed matched; the direction components matched except in 5 of 105,264 rows
of the mast, all at wind speeds near 0.5 m/s, where the direction is ill-defined. NWP data: Open-Meteo.com,
ECMWF IFS and AIFS, CC BY 4.0.

`benchmark/data/SHA256SUMS.txt` lists the SHA-256 checksum of every input file the paper used. Files marked
`rebuild` are written by `prepare_data.py` (and `make_vmd.py`) from the sources above and can be checked against it.

## Protocol

- Forecast origins every 10 minutes; input = the last 24 hours (144 steps); targets at +1, +6, +36 and +144 steps.
- Kelmarsh, buoy and mast: training from the start of the first year (the buoy record starts in April 2024) to
  31 October, validation 1 November to 31 December, test = the second year. SDWPF covers 2021 alone: training
  January to June, validation July, test August to December (`SPLITS` in `benchmark/code/common.py`). A training origin is kept only if its 24-hour target
  lies before the validation period, and likewise for validation against test.
- Gaps of up to 30 minutes are forward-filled in the inputs (causal); targets are scored only where a value
  was measured. Flat lines of 6 hours or more are removed as sensor faults. Scaling statistics come from the
  training data alone.
- Deep models: one network for the four horizons, with the loss of each horizon weighted by the inverse
  persistence MSE of that horizon on the training data; per-horizon checkpoints; up to 100 epochs; 5 seeds.
- Equal-information variants: LightGBM-res, LSTM-res and DLinear-res predict the residual of the
  persistence-climatology blend; LightGBM-spatial and LSTM-spatial read neighbouring turbines or turbine
  clusters and the wind direction.
- Chronos-2 (zero-shot): univariate (contexts 144 and 512) and with covariates. The point forecast is the
  median (0.5 quantile); 19 quantile levels are kept for the CRPS and the intervals. Covariates are
  forward-filled over at most 30 minutes and otherwise left missing, which the model masks.
- NWP: IFS-MOS, AIFS-MOS, MOS with the blend as an extra regressor, LightGBM+IFS and LightGBM+AIFS. The value
  issued 24 hours before the valid time serves the 6-hour horizon and the value issued 48 hours before serves
  the 24-hour horizon.
- VMD-LSTM is run four times: two leaky designs (VMD of the whole series) and two causal designs (VMD of each
  24-hour input window). The leaky-direct and causal designs differ in the scope of the decomposition alone.
- Significance: Diebold-Mariano tests on daily mean losses (Newey-West variance, Holm adjustment), the 90%
  model confidence set with a stationary bootstrap, and 95% block-bootstrap intervals for skill.
- Intervals: raw quantiles, conformalized quantile regression and adaptive conformal inference.

## Requirements

Python 3.12 and an NVIDIA GPU with CUDA. The model scripts stop with an error when no CUDA device is found.

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r benchmark/requirements.txt
```

## Run

From the repository root:

```bash
python -I benchmark/code/prepare_data.py benchmark/data/raw
# python -I benchmark/code/fetch_nwp.py            # optional: rebuild the shipped IFS and AIFS series from the saved responses
python -I benchmark/code/run_baselines.py          # references, ARIMA, LightGBM (point, quantile, spatial, NWP)
python -I benchmark/code/make_vmd.py               # leaky and causal VMD inputs
python -I benchmark/code/run_deep.py <dataset>     # deep and VMD models, 5 seeds
python -I benchmark/code/run_chronos.py            # zero-shot Chronos-2
python -I benchmark/code/select_variant.py         # PatchTST normalisation per horizon by validation loss
python -I benchmark/code/conformal.py              # conformal intervals
python -I benchmark/code/evaluate.py               # metrics, tests, seasons, application and probabilistic scores
python -I benchmark/code/key_numbers.py            # numbers quoted in the text
python -I benchmark/code/make_tables.py            # LaTeX tables
python -I benchmark/code/tab_best.py               # table of the best model per cell
python -I benchmark/code/make_figures.py all       # figures
```

Systematic map and appraisal: `prisma_search.py`, `prisma_prepare.py`, `prisma_harmonize.py`,
`prisma_analyse.py`, `prisma_table.py` and `prisma_figure.py` rebuild the flow diagram and the map from the
records in `bib_sources/`. `audit_agreement.py` measures the agreement between the two coding passes of the
appraisal, and `make_evidence_table.py` and `make_supp_audit_table.py` write the literature tables. The
`r1rev_*.py`, `r2rev_*.py` and `r3rev_*.py` scripts hold the analyses added during revision: inference against the blend,
block-length sensitivity, validation forecasts for every model and selection on validation data, bounds on
the gain over the blend, the causal covariate fill of Chronos-2, abstract coverage, search recall, the map by period and strong-wind
detection at a fixed threshold of 12 m/s.

`benchmark/code/check_vmd.py` checks the batched VMD against `vmdpy`.

## What is not included

- Raw and processed measurement data (about 2.7 GB): download them from the sources above and check the
  processed files against `benchmark/data/SHA256SUMS.txt`.
- Forecast files (`benchmark/results/preds/`, about 0.9 GB): rerun the scripts, or ask the authors.
- Abstracts of the screened records: they may be under copyright and were removed from every released file.
  The screening decisions, reasons, titles, DOIs and libraries are included.

## Licence

Code: MIT licence (see `LICENSE`). The datasets keep the licences of their sources.
