"""Causal temporal feature engineering for MetroGuard.

For each analog sensor, compute rolling summary statistics over multiple
look-back horizons (default: 5, 15, 60 minutes). All features are strictly
causal — at time t they use only observations from [t - w + 1, t], never
t + 1 onward. This is enforced by pandas' default rolling behavior.

Digital sensors get a rolling *mean* (fraction of the look-back spent ON)
only. Standard deviation / min / max on a 0/1 signal is degenerate.

Feature naming convention: <sensor>_<stat>_<lookback>min
    e.g. TP2_mean_5min, Motor_current_slope_60min, COMP_duty_15min

Total feature count with defaults: 7 sensors × 3 windows × 5 stats
                                 + 8 sensors × 3 windows × 1 stat
                                 = 129 features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


ANALOG = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current"]
DIGITAL = ["COMP", "DV_eletric", "Towers", "MPG", "LPS", "Pressure_switch", "Oil_level", "Caudal_impulses"]

DEFAULT_LOOKBACKS = [5, 15, 60]  # minutes


def _slope(x: np.ndarray) -> float:
    """OLS slope of y = a*t + b for evenly-spaced t = 0..n-1 against window values.

    NaN-safe: computed over the non-NaN subset of the window. Returns NaN if
    fewer than 2 valid points remain (slope is undefined).
    """
    y = x[~np.isnan(x)]
    n = len(y)
    if n < 2:
        return np.nan
    t = np.arange(n, dtype=np.float64)
    dt = t - t.mean()
    return float((dt * (y - y.mean())).sum() / (dt * dt).sum())


def build_features(
    windows: pd.DataFrame,
    lookbacks: list[int] = DEFAULT_LOOKBACKS,
) -> pd.DataFrame:
    """Compute rolling causal features on a 1-min windowed frame.

    Parameters
    ----------
    windows : DataFrame from aggregate_to_windows (1-min means, DatetimeIndex,
              NaN rows preserved for gaps).
    lookbacks : Rolling window sizes in minutes.

    Returns
    -------
    DataFrame indexed like `windows`, columns = engineered features.
    Rows near the very start (before enough history exists) will have NaN.
    """
    features: dict[str, pd.Series] = {}

    for sensor in ANALOG:
        s = windows[sensor]
        for w in lookbacks:
            r = s.rolling(window=w, min_periods=w // 2)
            features[f"{sensor}_mean_{w}min"] = r.mean()
            features[f"{sensor}_std_{w}min"] = r.std()
            features[f"{sensor}_min_{w}min"] = r.min()
            features[f"{sensor}_max_{w}min"] = r.max()
            features[f"{sensor}_slope_{w}min"] = r.apply(_slope, raw=True)

    for sensor in DIGITAL:
        s = windows[sensor]
        for w in lookbacks:
            features[f"{sensor}_duty_{w}min"] = s.rolling(
                window=w, min_periods=w // 2
            ).mean()

    return pd.DataFrame(features, index=windows.index)
