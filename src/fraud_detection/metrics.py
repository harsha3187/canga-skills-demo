"""Ranking metrics for rare fraud labels."""

import numpy as np
from numpy.typing import ArrayLike


def average_precision(labels: ArrayLike, scores: ArrayLike) -> float:
    """Return the average precision (AP) of scores, where a higher score means more likely fraud.

    This is scikit-learn's average_precision_score: for each distinct score, highest first, add
    the recall gained at that threshold times the precision there. Rows with equal scores share one
    threshold, so their input order never changes the result. Labels are 1 for fraud and 0
    otherwise; AP is undefined without a fraud row.
    """
    y = np.asarray(labels, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    if y.ndim != 1 or s.ndim != 1:
        raise ValueError(f"labels and scores must be 1-D, got shapes {y.shape} and {s.shape}")
    if y.size != s.size:
        raise ValueError(f"labels and scores must have the same length, got {y.size} and {s.size}")
    if y.size == 0:
        raise ValueError("average precision needs at least one row")
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("labels must be 0 or 1")
    if not np.isfinite(s).all():
        raise ValueError("scores must be finite")
    fraud_total = y.sum()
    if fraud_total == 0:
        raise ValueError("average precision is undefined without a fraud row")

    order = np.argsort(-s, kind="stable")
    sorted_scores = s[order]
    # The last row of each run of equal scores is where that threshold's counts are read.
    threshold_ends = np.append(np.flatnonzero(np.diff(sorted_scores)), s.size - 1)
    true_positives = np.cumsum(y[order])[threshold_ends]
    precision = true_positives / (threshold_ends + 1)
    fraud_gain = np.diff(true_positives, prepend=0.0)
    # Sum only the thresholds that gain fraud rows: thresholds with only legitimate rows add
    # nothing, but they would change NumPy's summation order and so the last bit of AP.
    gained = fraud_gain > 0
    # Divide by the fraud count once, not per threshold, so a perfect ranking gives exactly 1.0
    # and rounding can never push AP above 1.0.
    return float(np.sum(fraud_gain[gained] * precision[gained]) / fraud_total)
