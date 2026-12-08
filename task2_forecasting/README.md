# Task 2 — I-94 Traffic Volume Forecasting

Uses 12 or 24 hours of history to forecast `traffic_volume` for the next 5 consecutive hours.

## Running

Run from the project root. Place the CSV at `task2_forecasting/data/raw/Metro_Interstate_Traffic_Volume.csv`.

```powershell
uv sync --locked
.\.venv\Scripts\Activate.ps1
python -m task2_forecasting.preprocessing
python -m task2_forecasting.train
python -m task2_forecasting.evaluate
```

`preprocessing` creates `task2_forecasting/data/processed/traffic_hourly.csv`. `train` creates the table itself if it does not exist yet. Rerun `preprocessing` when the raw CSV changes. The data folder is not pushed to git, so you need to provide the raw CSV yourself.

## Pipeline and files

```text
Raw CSV → preprocessing.py → hourly processed table
       → train statistics and windows → train.py calls model.py
       → validation selects the configuration → train the no-attention version
       → evaluate.py uses metrics.py to evaluate on test → artifacts/
```

`predict.py` uses the same feature processing and the saved statistics to forecast new data.

## Building the processed table

The raw CSV has 48,204 rows, covering 40,575 observed hours. The full hourly grid has 52,551 hours, including 11,976 hours with missing traffic volume.

| Column | Handling |
|---|---|
| `date_time` | Accepts ISO or month/day/year (with or without seconds), merges duplicate timestamps, builds a grid with one row per hour. |
| `traffic_volume` | Converted to numbers; values that cannot be parsed become NaN. For duplicate timestamps, the first non-missing value is kept. Missing hours stay NaN. |
| `temp` | Marks values ≤ 0 K as missing, takes the median of valid values in the same hour. |
| `rain_1h` | Marks negative values and 9831.3 as missing, takes the median in the same hour. Keeps 0 values. |
| `snow_1h` | Marks negative values as missing, takes the median in the same hour. Keeps 0 values. |
| `clouds_all` | Keeps the 0–100% range, takes the median of valid values in the same hour. |
| `weather_main` | Multi-hot per hour. When `Rain` and `Drizzle` occur together, both columns are set. |
| `weather_main_missing` | Equals 1 when all weather-type columns of that hour are 0. |
| `holiday` | Creates `is_holiday`. A day with a holiday label gets 1 for every hour of that day. |
| `weather_description` | Dropped from the table. |

The processed table keeps missing measurements. Imputation and standardization are applied when building model inputs.

## Splits and windows

| Split | Label time |
|---|---|
| Train | Before 2017-05-10 05:00 |
| Validation | From 2017-05-10 05:00 to before 2018-01-19 15:00 |
| Test | From 2018-01-19 15:00 to the end of the data |

Windows slide one hour at a time and contain 12/24 hours of history and 5 hours of labels. All 5 labels must belong to the same split. The history may start at the end of the previous split. A window with any missing traffic label is excluded from training and evaluation.

| Method | Handling of missing traffic in the history |
|---|---|
| `complete` | Keeps only windows with complete measurements. |
| `hybrid` | Allows at most 1 missing hour. Inside the history, uses the mean of the two neighboring hours; at the edges, uses the weekday–hour median from train. |
| `profile` | Allows at most 1 missing hour, filled with the weekday–hour median from train. |

If a weekday–hour group has no train measurements, the profile median is taken from the weekday/weekend group at the same hour; if that is still empty, the median traffic volume over all of train is used.

Traffic volume is standardized with the mean and standard deviation of the real train measurements. The four numeric weather variables are filled with the train median, then standardized with the train mean and standard deviation. A missing flag is kept for each variable. The statistics are saved for reuse in validation, test and forecasting.

Weather type names are currently derived from the whole processed table. Holiday labels are spread by day from the CSV. In deployment, the holiday calendar known at forecast time must be provided.

## Inputs and model

| Input | Features | Shape per sample |
|---|---|---|
| Encoder | Traffic volume, traffic missing flag, 4 hour and weekday sin/cos, `is_holiday`, 4 numeric weather variables, 4 matching missing flags, 11 weather types, `weather_main_missing` | 12 × 27 or 24 × 27 |
| Decoder | `hour_sin`, `weekday_sin`, `hour_cos`, `weekday_cos`, `is_holiday` | 5 × 5 |
| Label | 5 measured traffic volumes, standardized during training | 5 |

```text
History → Encoder GRU(24) → all states → Attention
                       → final state → Decoder GRU(24)
Future calendar ──────────────────────────→ Decoder
Decoder + context → Concatenate → Dense(1) → Reshape(5)
```

Attention uses the decoder states as the query, the encoder states as key/value, and a learned scale factor. The no-attention version passes the decoder sequence directly to Dense(1). The output is converted back to vehicles/hour and clipped at 0 with `maximum(prediction, 0)` before validation/test scoring or forecast output. The training loss is still MSE on the standardized scale, without this clipping.

## Training and configuration selection

1. Train 6 attention configurations, combining 12/24 hours with complete/hybrid/profile.
2. Take the intersection of valid forecast start times across all 6 configurations, compute `selection_MAE` on these shared validation windows and pick the lowest value. On equal MAE, prefer the configuration with more valid validation windows. Test is not used for selection.
3. Retrain the selected configuration with attention turned off.
4. Evaluate both versions on the same test windows.

7 runs in total. Each run resets seed 42 and uses Adam, MSE, batch size 256 and at most 20 epochs. Early stopping on `val_loss` with patience 3, restoring the best weights.

The overall MAE (`overall.MAE`) is still computed on each configuration's own valid windows, to report performance and coverage. Only `selection_MAE` on the shared intersection is used for selection; `selection_windows` records the number of shared windows. The report also includes `paired_lookback_MAE` on the intersection of validation times between 12h and 24h for each method, and `missing_history` for the group with missing traffic history. The no-attention version is only used for comparison after selection and does not take part in selecting among the 6 configurations.

## Results and artifacts

```text
artifacts/
├── 12h_complete_attention/
├── 12h_hybrid_attention/
├── 12h_profile_attention/
├── 24h_complete_attention/
├── 24h_hybrid_attention/
├── 24h_profile_attention/
├── <selected configuration>_no_attention/
└── comparison.json
```

| File | Contents |
|---|---|
| `comparison.json` | Validation summary, selected configuration, selection rule, test results and coverage. |
| `model.keras` | Model and trained weights of each configuration. |
| `preprocessing.json` | Train statistics, column order, lookback, imputation method and attention flag. |
| `history.json` | `loss` and `val_loss` for each epoch. |
| `loss.png` | Train/validation loss plot of each configuration. |
| `loss_comparison.png` | Combined plot of all 7 configurations at the artifacts root; one color per configuration, solid line for train, dashed for validation. Created automatically after the no-attention configuration finishes training. The loss is MSE on the standardized scale, not MAE in vehicles/hour. |
| `validation.json` | Validation metrics of each configuration. |
| `test.json` | Test metrics of the two versions compared at the end. |
| `test_predictions.npz` | `actual`, `predicted`, `target_times` and `groups` for analysis or plotting. |

At startup, `train` deletes the managed configuration folders (12h/24h × complete/hybrid/profile × attention/no_attention) and the old `comparison.json` and `loss_comparison.png`, then writes new results. Back up `artifacts/` first if you need to keep the previous run. Running the `evaluate` module only reads `comparison.json` to print tables and does not rerun inference; metrics are computed and saved when `train` calls `evaluate()`. MAE and RMSE are in vehicles/hour; R² and NSE have no unit. Metrics are computed after converting forecasts back to the original traffic scale: overall, per forecast hour, and per group `complete`/`interior`/`first`/`last`. R² and NSE use the same formula, so they are identical, and they are undefined when the labels have zero variance. Aggregate metrics flatten all 5 hours, so every forecast–observation pair has the same weight.

Coverage consists of `candidates` (windows considered), `predictable` (complete inputs) and `evaluable` (complete inputs and all 5 real labels). The test set was seen in earlier experiments, so the new results are a continued evaluation on the same period.

## Current results (seed 42)

The numbers come from `artifacts/comparison.json` of the latest full training run, not an average over several seeds. The later code simplification was checked for equivalent data output and with trial train/predict runs; the full training has not been rerun since the simplification.

MAE/RMSE are in vehicles/hour. The selection MAE is computed on 5,747 shared windows; the overall MAE/RMSE use each configuration's own number of windows shown in the table.

| Configuration | Validation windows | MAE | RMSE | Selection MAE |
|---|---:|---:|---:|---:|
| `12h_complete_attention` | 5886 | 263.224 | 388.448 | 262.835 |
| `12h_hybrid_attention` | 5990 | 254.458 | 377.953 | 254.318 |
| `12h_profile_attention` | 5990 | 254.781 | 378.306 | 254.614 |
| `24h_complete_attention` | 5747 | 245.564 | 371.561 | 245.564 |
| `24h_hybrid_attention` | 5942 | 240.940 | 367.593 | 242.093 |
| `24h_profile_attention` | 5942 | 240.878 | 367.456 | 242.040 |
| `24h_profile_no_attention` | 5942 | 246.339 | 369.779 | — |

Selected configuration: **`24h_profile_attention`**. Profile beats hybrid by only about 0.054 vehicles/hour on the validation intersection, so one seed is not enough to conclude that profile is clearly better.

| Test configuration | Windows | MAE | RMSE | R² = NSE |
|---|---:|---:|---:|---:|
| `24h_profile_attention` | 5993 | 223.037 | 334.646 | 0.971 |
| `24h_profile_no_attention` | 5993 | 225.883 | 331.348 | 0.972 |

Both versions use the same 5,993 test windows (98.2% of the 6,101 windows considered), i.e. 29,965 forecast–label pairs. Attention has the lower MAE, while the no-attention version has the lower RMSE.

## Forecasting

Example with a saved model, run from the project root.

```powershell
python -m task2_forecasting.predict --model-dir task2_forecasting/artifacts/24h_profile_attention --csv task2_forecasting/data/raw/Metro_Interstate_Traffic_Volume.csv
```

`predict` takes the last 12/24 hours depending on the model, processes the features with the saved statistics, then prints JSON with the 5 hours right after the last CSV timestamp and their forecast traffic volume. Missing traffic hours in the history are filled with the model's method; unlike training, the limit on missing hours is not checked.

Add `--holiday-date YYYY-MM-DD` to provide a known future holiday; it can be repeated for several days. Days not labeled in the CSV or by this option are treated as regular days.

## Data source

The Metro Interstate Traffic Volume dataset was published by John Hogue in 2019 under the CC BY 4.0 license.

[UCI Machine Learning Repository](https://doi.org/10.24432/C5X60B) · [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/)
