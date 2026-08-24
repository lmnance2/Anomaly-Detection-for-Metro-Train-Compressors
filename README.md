# MetroGuard — Early-Warning Anomaly Detection for Metro Train Compressors

Time-series ML experiment: can temporal patterns in compressor sensor data reveal abnormal behavior *before* a documented failure occurs?

Uses the [MetroPT-3 dataset](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset) (~1.5M rows, 15 sensors, documented failure periods).

Full methodology in [`project-design-document.md`](./project-design-document.md).

## Quickstart

```powershell
# 1. install deps
pip install -r requirements.txt

# 2. download the dataset (~220 MB, one-time)
python src/download_data.py

# 3. open the notebook
jupyter notebook notebooks/
```

## Layout

```
data/raw/          # MetroPT3.csv (gitignored)
data/processed/    # windowed + featurized frames (gitignored)
notebooks/         # exploratory analysis and result plots
src/               # reusable modules — windowing, features, evaluation harness
results/           # final plots + metrics (gitignored)
```
