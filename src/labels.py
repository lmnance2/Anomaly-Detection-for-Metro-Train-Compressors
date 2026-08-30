"""Assign per-window labels for supervised training and evaluation.

Three-way labeling given a windowed time grid and the documented FAILURES table:

    normal   — regular operation (majority class)
    warning  — inside the pre-failure look-back window (positive class)
    failure  — during the documented failure event itself

The warning window is [failure.start - warning_minutes, failure.start).
The failure region is [failure.start, failure.end].
If a warning window would overlap a prior failure region, failure wins
(applied second) — this keeps semantics consistent even for closely-spaced
events, though at 60min the current FAILURES table has no such overlap.
"""
from __future__ import annotations

import pandas as pd


def make_labels(
    index: pd.DatetimeIndex,
    failures: pd.DataFrame,
    warning_minutes: int = 60,
) -> pd.Series:
    """Return a per-timestamp categorical label series aligned to `index`.

    Parameters
    ----------
    index : DatetimeIndex of the windowed frame (as produced by aggregate_to_windows).
    failures : DataFrame with 'start' and 'end' Timestamp columns (see src.failures).
    warning_minutes : Look-back length in minutes for the pre-failure warning window.
    """
    labels = pd.Series("normal", index=index, name="label", dtype=object)
    warning_delta = pd.Timedelta(minutes=warning_minutes)

    for _, ev in failures.iterrows():
        warning_mask = (index >= ev.start - warning_delta) & (index < ev.start)
        labels.loc[warning_mask] = "warning"

    for _, ev in failures.iterrows():
        failure_mask = (index >= ev.start) & (index <= ev.end)
        labels.loc[failure_mask] = "failure"

    return labels.astype(pd.CategoricalDtype(["normal", "warning", "failure"], ordered=False))
