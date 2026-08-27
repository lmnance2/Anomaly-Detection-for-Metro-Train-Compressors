"""Aggregate raw MetroPT-3 samples onto a uniformly-spaced time grid.

The raw CSV is sampled at ~10 seconds but is irregular (varies 8–13s, with
331 multi-minute gaps totaling ~909 hours across 7 months). Modeling and
evaluation expect a fixed step, so we bin samples into equal-width windows
and take the mean per window.

This step deliberately keeps things simple:
  - Mean-only aggregation (feature engineering lives in Step 6)
  - Empty windows produce NaN rows so the timestamp grid stays uniform
    (downstream code can detect gaps via .isna())
"""
from __future__ import annotations

import pandas as pd


def aggregate_to_windows(df: pd.DataFrame, window: str = "1min") -> pd.DataFrame:
    """Bin a raw sensor DataFrame into equal-width time windows.

    Parameters
    ----------
    df : DataFrame with a DatetimeIndex (as produced by loading MetroPT3.csv).
    window : Pandas offset alias — "1min", "30s", "5min", etc.

    Returns
    -------
    DataFrame indexed by window start, one row per window, mean of each column.
    Windows containing no raw samples yield all-NaN rows (kept, not dropped).
    """
    return df.resample(window).mean()
