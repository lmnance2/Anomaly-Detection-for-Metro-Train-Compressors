"""Documented failure periods in the MetroPT-3 dataset.

Sourced from the paper accompanying the UCI release (Veloso et al., 2022).
These ground-truth intervals are used for:
  - Marking failure regions on exploration plots (Step 2)
  - Building supervised warning-window labels (Step 4)
  - Event-level detection scoring in the evaluation harness (Step 5)

Kept in src/ so the notebook and downstream modules never disagree on when
failures occurred.
"""
from __future__ import annotations

import pandas as pd


FAILURES: pd.DataFrame = pd.DataFrame(
    [
        ("2020-04-18 00:00", "2020-04-18 23:59", "air_leak"),
        ("2020-05-29 23:30", "2020-05-30 06:00", "air_leak"),
        ("2020-06-05 10:00", "2020-06-07 14:30", "air_leak"),
        ("2020-07-15 14:30", "2020-07-15 19:00", "oil_leak"),
    ],
    columns=["start", "end", "kind"],
).assign(
    start=lambda d: pd.to_datetime(d["start"]),
    end=lambda d: pd.to_datetime(d["end"]),
)
