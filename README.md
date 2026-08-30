# MetroGuard — Early-Warning Anomaly Detection for Metro Train Compressors

Time-series ML experiment: can temporal patterns in compressor sensor data reveal abnormal behavior *before* a documented failure occurs?

Uses the [MetroPT-3 dataset](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset) (~1.5M rows, 15 sensors, 4 documented failures across 7 months).

## Approach

```
raw 10s samples → 1-min aggregation → causal rolling features (5/15/60 min)
                → chronological split → Isolation Forest + XGBoost
                → event-level evaluation
```

- **Chronological split** at 2020-06-01 (2 training failures, 2 test failures — one is a novel failure mode).
- **129 features** per window: mean, std, min, max, OLS slope over three rolling horizons for each analog sensor; duty cycle for each digital sensor. All strictly causal.
- **Event-level metrics** (not per-sample): PR-AUC, precision/recall at threshold, false-alarm rate per hour, event detection, and lead time.
- **Identical threshold recipe** (99th percentile of training-normal scores) for both models — apples-to-apples comparison.

## Results

| metric              | Isolation Forest | XGBoost   |
| ------------------- | ---------------- | --------- |
| PR-AUC              | 0.005            | 0.001     |
| Recall              | 0.00             | 0.075     |
| False alarms / hour | 0.21             | 1.81      |
| Events detected     | **0 / 2**        | **1 / 2** |
| Mean lead time      | —                | 9 min     |

XGBoost detected the test-set air leak 9 minutes before it occurred. Neither model detected the oil leak — a failure mode the training data never saw, showing the honest limit of supervised generalization from only 120 positive training examples.

## Quickstart

```powershell
pip install -r requirements.txt
python src/download_data.py           # ~220 MB, one-time
jupyter notebook notebooks/           # runs the whole pipeline top-to-bottom
```

## Layout

```
data/raw/          # MetroPT3.csv (gitignored)
data/processed/    # windowed + featurized parquet frames (gitignored)
notebooks/         # 01_exploration.ipynb — full pipeline end-to-end
src/
  ├── download_data.py   # UCI fetch
  ├── failures.py        # documented failure timestamps
  ├── windowing.py       # 10s → 1-min aggregation
  ├── labels.py          # 3-way normal/warning/failure labels
  ├── features.py        # causal rolling features
  └── evaluation.py      # chronological split + event-aware metrics
```
