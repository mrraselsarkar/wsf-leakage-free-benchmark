# Supplementary Data

Results of the benchmark in "Wind Speed Forecasting Across Time Horizons: A Critical Review and a Leakage-Free Benchmark". Each CSV file below is also a sheet of Supplementary_Data.xlsx. The appendix tables of the paper show selected rows of these files. All numbers come from the test periods described in Section 7 of the paper. benchmark/code/make_tables.py writes every file.

## point_forecasts.csv

Point-forecast scores over the whole test period (Tables C.1 to C.3 and C.9). 413 rows.

| Column | Description | Unit |
|---|---|---|
| dataset | Dataset identifier in the code |  |
| dataset_name | Dataset name used in the paper |  |
| model | Model identifier in the code |  |
| model_name | Model name used in the paper |  |
| group | Model group of Table C.1: the first six hold the 23 leakage-free forecasters; Variants are ablations and alternative settings; Leaky rows decompose the whole series and are not valid forecasts; Other marks models used for intervals alone |  |
| horizon | Lead time |  |
| h | Lead time in 10-minute steps | steps |
| MAE | Mean absolute error, mean over seeds | m/s |
| RMSE | Root mean square error, mean over seeds | m/s |
| RMSE_sd | Standard deviation of the RMSE over seeds (0 for single runs) | m/s |
| bias | Mean error, forecast minus observation | m/s |
| skill | 1 - RMSE / RMSE of persistence | fraction |
| skill_pool | Skill over persistence from squared errors pooled over seeds | fraction |
| skill_lo | Lower end of the 95% stationary-bootstrap interval of skill_pool (blocks of days, mean 5 days) | fraction |
| skill_hi | Upper end of the same interval | fraction |
| skill_blend | Skill over the blend reference, pooled over seeds | fraction |
| skill_blend_lo | Lower end of its 95% bootstrap interval | fraction |
| skill_blend_hi | Upper end of its 95% bootstrap interval | fraction |
| dm_stat | Diebold-Mariano statistic against persistence on daily mean squared errors |  |
| dm_p | Two-sided p-value of the DM test |  |
| dm_days | Days used by the DM test | days |
| dm_lag | Newey-West lag of the DM test | days |
| n_seeds | Number of seeds |  |
| dm_p_holm | DM p-value after Holm adjustment over the models of the dataset and horizon |  |
| in_mcs | Member of the 90% model confidence set (mean block 5 days); empty outside the main comparison |  |
| mcs_p | MCS p-value |  |
| in_mcs_b3 | Member of the MCS with mean blocks of 3 days |  |
| in_mcs_b10 | Member of the MCS with mean blocks of 10 days |  |
| n_days | Days in the MCS loss series | days |
| n_candidates | Models that entered the MCS |  |

## point_forecasts_by_seed.csv

Point-forecast scores of every seed. 1,213 rows.

| Column | Description | Unit |
|---|---|---|
| dataset | Dataset identifier in the code |  |
| dataset_name | Dataset name used in the paper |  |
| model | Model identifier in the code |  |
| model_name | Model name used in the paper |  |
| group | Model group of Table C.1: the first six hold the 23 leakage-free forecasters; Variants are ablations and alternative settings; Leaky rows decompose the whole series and are not valid forecasts; Other marks models used for intervals alone |  |
| horizon | Lead time |  |
| h | Lead time in 10-minute steps | steps |
| seed | Seed index |  |
| MAE | Mean absolute error | m/s |
| RMSE | Root mean square error | m/s |
| bias | Mean error, forecast minus observation | m/s |
| skill | 1 - RMSE / RMSE of persistence | fraction |

## seasons.csv

RMSE by meteorological season of the forecast origin (Table C.4); seasons with fewer than 1,000 origins are left out. 1,548 rows.

| Column | Description | Unit |
|---|---|---|
| dataset | Dataset identifier in the code |  |
| dataset_name | Dataset name used in the paper |  |
| model | Model identifier in the code |  |
| model_name | Model name used in the paper |  |
| group | Model group of Table C.1: the first six hold the 23 leakage-free forecasters; Variants are ablations and alternative settings; Leaky rows decompose the whole series and are not valid forecasts; Other marks models used for intervals alone |  |
| horizon | Lead time |  |
| season | DJF, MAM, JJA or SON |  |
| n | Forecast origins in the season |  |
| RMSE | RMSE in the season, mean over seeds | m/s |
| RMSE_persistence | RMSE of persistence in the season | m/s |
| RMSE_blend | RMSE of the blend reference in the season | m/s |
| skill_persistence | 1 - RMSE / RMSE_persistence | fraction |
| skill_blend | 1 - RMSE / RMSE_blend | fraction |

## wind_regimes.csv

RMSE by the observed wind speed at the target time (Table C.11); regimes with fewer than 200 origins are left out. 1,239 rows.

| Column | Description | Unit |
|---|---|---|
| dataset | Dataset identifier in the code |  |
| dataset_name | Dataset name used in the paper |  |
| model | Model identifier in the code |  |
| model_name | Model name used in the paper |  |
| group | Model group of Table C.1: the first six hold the 23 leakage-free forecasters; Variants are ablations and alternative settings; Leaky rows decompose the whole series and are not valid forecasts; Other marks models used for intervals alone |  |
| horizon | Lead time |  |
| regime | Calm below 4 m/s, moderate 4 to 12 m/s, strong 12 m/s or more |  |
| n | Forecast origins in the regime |  |
| RMSE | RMSE in the regime, mean over seeds | m/s |
| RMSE_persistence | RMSE of persistence in the regime | m/s |
| bias | Mean error in the regime | m/s |
| skill_persistence | 1 - RMSE / RMSE_persistence | fraction |

## application_scores.csv

Application scores (Tables C.5 and C.6). 413 rows.

| Column | Description | Unit |
|---|---|---|
| dataset | Dataset identifier in the code |  |
| dataset_name | Dataset name used in the paper |  |
| model | Model identifier in the code |  |
| model_name | Model name used in the paper |  |
| group | Model group of Table C.1: the first six hold the 23 leakage-free forecasters; Variants are ablations and alternative settings; Leaky rows decompose the whole series and are not valid forecasts; Other marks models used for intervals alone |  |
| horizon | Lead time |  |
| power_nrmse_pct | RMSE of power through the empirical power curve, mean over seeds (turbine and mast) | % of 2,050 kW |
| bias | Mean error of wind speed (turbine and mast) | m/s |
| threshold | Ramp threshold for this lead time on the farm, or strong-wind threshold at the buoy | m/s |
| event_rate | Share of test origins with an observed event | fraction |
| forecast_rate | Share of test origins with a forecast event, mean over seeds | fraction |
| POD | Probability of detection, mean over seeds | fraction |
| FAR | False alarm ratio, mean over seeds; empty when no event was forecast | fraction |
| CSI | Critical success index, mean over seeds | fraction |

## application_scores_fixed12.csv

Strong-wind detection at the buoy with a fixed threshold of 12 m/s (Section 7.4, robustness check; computed by r3rev_fixed_events.py from the saved forecasts, same seeds and masks as application_scores). 103 rows.

| Column | Description | Unit |
|---|---|---|
| dataset | Dataset identifier in the code |  |
| dataset_name | Dataset name used in the paper |  |
| model | Model identifier in the code |  |
| model_name | Model name used in the paper |  |
| group | Model group of Table C.1: the first six hold the 23 leakage-free forecasters; Variants are ablations and alternative settings; Leaky rows decompose the whole series and are not valid forecasts; Other marks models used for intervals alone |  |
| horizon | Lead time |  |
| threshold | Fixed strong-wind threshold | m/s |
| event_rate | Share of test origins with an observed event (wind speed at the target time of 12 m/s or more) | fraction |
| forecast_rate | Share of test origins with a forecast event, mean over seeds | fraction |
| POD | Probability of detection, mean over seeds | fraction |
| FAR | False alarm ratio, mean over seeds; empty when no event was forecast | fraction |
| CSI | Critical success index, mean over seeds | fraction |
| n_origins | Test origins scored |  |
| n_events | Test origins with an observed event |  |

## probabilistic_scores.csv

Scores of the 80% intervals and of the quantiles (Tables C.7 and C.8). 160 rows.

| Column | Description | Unit |
|---|---|---|
| dataset | Dataset identifier in the code |  |
| dataset_name | Dataset name used in the paper |  |
| model | Model identifier in the code |  |
| model_name | Model name used in the paper |  |
| group | Model group of Table C.1: the first six hold the 23 leakage-free forecasters; Variants are ablations and alternative settings; Leaky rows decompose the whole series and are not valid forecasts; Other marks models used for intervals alone |  |
| horizon | Lead time |  |
| h | Lead time in 10-minute steps | steps |
| PICP80 | Coverage of the 80% interval | fraction |
| PINAW80 | Mean width of the 80% interval divided by the range of the test observations | fraction |
| Winkler80 | Winkler interval score of the 80% interval | m/s |
| CRPS | Continuous ranked probability score from the 19 quantiles | m/s |
| pinball | Pinball loss averaged over the 10%, 50% and 90% quantiles | m/s |
| PICP80_DJF | Coverage in December to February; empty with fewer than 1,000 origins | fraction |
| PICP80_MAM | Coverage in March to May | fraction |
| PICP80_JJA | Coverage in June to August | fraction |
| PICP80_SON | Coverage in September to November | fraction |

## nwp_versions.csv

NWP-based forecasts before and after the switch to the operational AIFS on 18 February 2025 (Table C.10). 32 rows.

| Column | Description | Unit |
|---|---|---|
| dataset | Dataset identifier in the code |  |
| dataset_name | Dataset name used in the paper |  |
| model | Model identifier in the code |  |
| model_name | Model name used in the paper |  |
| group | Model group of Table C.1: the first six hold the 23 leakage-free forecasters; Variants are ablations and alternative settings; Leaky rows decompose the whole series and are not valid forecasts; Other marks models used for intervals alone |  |
| horizon | Lead time |  |
| period | Experimental or operational AIFS period of the target time |  |
| n | Target times in the period |  |
| RMSE | RMSE of the first run | m/s |
| RMSE_persistence | RMSE of persistence in the period | m/s |
| RMSE_blend | RMSE of the blend reference in the period | m/s |

## runtimes.csv

Wall-clock time (Table B.2). 86 rows.

| Column | Description | Unit |
|---|---|---|
| dataset | Dataset identifier in the code |  |
| dataset_name | Dataset name used in the paper |  |
| model | Model identifier in the code |  |
| model_name | Model name used in the paper |  |
| sec | Wall-clock time; deep models per seed | s |
| kind | Hardware and scope of the time |  |
| epochs | Mean epochs until early stopping (deep models) |  |
| params | Trainable parameters (deep models) |  |
