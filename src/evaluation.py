"""Evaluation harness for MetroGuard.

Two responsibilities:

1. **Chronological split** — a time-based train/test partition. No shuffling
   (which would let future information leak into past predictions).

2. **Metrics** — computed identically for every model so baseline, main model,
   and any ablation produce directly comparable numbers:

     pr_auc                — ranking metric robust to severe class imbalance
     precision / recall    — at an operator-chosen alert threshold
     false_alarm_per_hour  — alerts fired during normal operation, per hour
     event_detection       — for each documented failure, did any alert fire
                             in its warning window? Lead time if detected.

Failure windows themselves are excluded from precision/recall/PR-AUC: the
question is whether the model predicts a *pre-failure* state, not whether it
recognises an ongoing failure.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, recall_score


# ---------- Split ----------

def chronological_split(
    index: pd.DatetimeIndex, split_time: str | pd.Timestamp
) -> tuple[np.ndarray, np.ndarray]:
    """Return (train_mask, test_mask) boolean arrays over `index`.

    Everything strictly before `split_time` is train; everything at or after
    is test. No overlap, no shuffle.
    """
    ts = pd.Timestamp(split_time)
    train = np.asarray(index < ts)
    test = np.asarray(index >= ts)
    return train, test


# ---------- Event-level detection ----------

@dataclass
class EventOutcome:
    kind: str
    start: pd.Timestamp
    detected: bool
    lead_time_min: Optional[float]  # None if undetected


def event_detection(
    scores: pd.Series,
    failures: pd.DataFrame,
    threshold: float,
    warning_minutes: int = 60,
) -> list[EventOutcome]:
    """For each failure, check whether any alert fired in its warning window.

    Alert = score >= threshold. Lead time (minutes) is measured from the
    first such alert to the failure's start timestamp.
    """
    warning_delta = pd.Timedelta(minutes=warning_minutes)
    outcomes = []
    for _, ev in failures.iterrows():
        window = scores.loc[
            (scores.index >= ev.start - warning_delta) & (scores.index < ev.start)
        ]
        alerts = window[window >= threshold]
        if len(alerts) > 0:
            lead = (ev.start - alerts.index[0]).total_seconds() / 60
            outcomes.append(EventOutcome(ev.kind, ev.start, True, round(lead, 1)))
        else:
            outcomes.append(EventOutcome(ev.kind, ev.start, False, None))
    return outcomes


# ---------- Window-level metrics ----------

def false_alarm_per_hour(
    scores: pd.Series, labels: pd.Series, threshold: float
) -> float:
    """Alerts fired during normal windows, expressed per hour of normal time.

    Assumes 1-minute windows (matches the Step 3 aggregation grid).
    """
    normal = (labels == "normal").to_numpy()
    n_alerts = int(np.sum(scores.to_numpy()[normal] >= threshold))
    normal_hours = normal.sum() / 60
    return n_alerts / normal_hours if normal_hours > 0 else float("nan")


# ---------- One-call bundle ----------

def report(
    scores: pd.Series,
    labels: pd.Series,
    failures: pd.DataFrame,
    threshold: float,
    warning_minutes: int = 60,
) -> dict:
    """Compute every metric and return as a single dict — the 'report card'.

    Inputs are typically the *test-set* subsets of scores + labels; failures
    is the subset of documented events falling inside the test window.
    """
    eval_mask = (labels != "failure").to_numpy()
    y_true = (labels[eval_mask] == "warning").astype(int).to_numpy()
    y_score = scores.to_numpy()[eval_mask]
    y_pred = (y_score >= threshold).astype(int)

    events = event_detection(scores, failures, threshold, warning_minutes)
    lead_times = [e.lead_time_min for e in events if e.detected]

    return {
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "false_alarm_per_hour": false_alarm_per_hour(scores, labels, threshold),
        "events_detected": f"{sum(e.detected for e in events)}/{len(events)}",
        "mean_lead_time_min": float(np.mean(lead_times)) if lead_times else None,
        "events": [asdict(e) for e in events],
    }
