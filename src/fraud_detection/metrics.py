"""Ranking metrics for rare fraud labels."""

import hashlib
import math
import operator
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

# The two-sided 95% quantile of the standard normal distribution.
_Z_95 = 1.959963984540054


def _labels_and_scores(
    labels: ArrayLike, scores: ArrayLike, metric: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return labels and scores as float64 arrays after checking them."""
    y = np.asarray(labels, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    if y.ndim != 1 or s.ndim != 1:
        raise ValueError(f"labels and scores must be 1-D, got shapes {y.shape} and {s.shape}")
    if y.size != s.size:
        raise ValueError(f"labels and scores must have the same length, got {y.size} and {s.size}")
    if y.size == 0:
        raise ValueError(f"{metric} needs at least one row")
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("labels must be 0 or 1")
    if not np.isfinite(s).all():
        raise ValueError("scores must be finite")
    return y, s


def _ranked_groups(y: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return each distinct score, highest first, with the fraud and row counts at or above it.

    Rows with equal scores form one group, so a threshold at a group's score flags all of them.
    """
    order = np.argsort(-s, kind="stable")
    sorted_scores = s[order]
    # Compare neighbours rather than subtract them: the largest float64 minus the smallest
    # overflows.
    group_ends = np.append(np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), s.size - 1)
    fraud_at_or_above = np.cumsum(y[order].astype(np.int64))[group_ends]
    rows_at_or_above = (group_ends + 1).astype(np.int64)
    return sorted_scores[group_ends], fraud_at_or_above, rows_at_or_above


def average_precision(labels: ArrayLike, scores: ArrayLike) -> float:
    """Return the average precision (AP) of scores, where a higher score means more likely fraud.

    This is scikit-learn's average_precision_score: for each distinct score, highest first, add
    the recall gained at that threshold times the precision there. Rows with equal scores share one
    threshold, so their input order never changes the result. Labels are 1 for fraud and 0
    otherwise; AP is undefined without a fraud row.
    """
    y, s = _labels_and_scores(labels, scores, "average precision")
    fraud_total = y.sum()
    if fraud_total == 0:
        raise ValueError("average precision is undefined without a fraud row")

    _, fraud_at_or_above, rows_at_or_above = _ranked_groups(y, s)
    true_positives = fraud_at_or_above.astype(np.float64)
    precision = true_positives / rows_at_or_above
    fraud_gain = np.diff(true_positives, prepend=0.0)
    # Sum only the thresholds that gain fraud rows: thresholds with only legitimate rows add
    # nothing, but they would change NumPy's summation order and so the last bit of AP.
    gained = fraud_gain > 0
    # Divide by the fraud count once, not per threshold, so a perfect ranking gives exactly 1.0
    # and rounding can never push AP above 1.0.
    return float(np.sum(fraud_gain[gained] * precision[gained]) / fraud_total)


def roc_auc(labels: ArrayLike, scores: ArrayLike) -> float:
    """Return the area under the ROC curve, where a higher score means more likely fraud.

    This is the chance that a random fraud row scores above a random legitimate row, with a tie
    counting half. It needs at least one row of each class.
    """
    y, s = _labels_and_scores(labels, scores, "ROC-AUC")
    _, fraud_at_or_above, rows_at_or_above = _ranked_groups(y, s)
    fraud_total = int(fraud_at_or_above[-1])
    legitimate_total = int(rows_at_or_above[-1]) - fraud_total
    if fraud_total == 0 or legitimate_total == 0:
        raise ValueError("ROC-AUC needs at least one fraud row and one legitimate row")

    legitimate_at_or_above = rows_at_or_above - fraud_at_or_above
    fraud_in_group = np.diff(fraud_at_or_above, prepend=0)
    legitimate_in_group = np.diff(legitimate_at_or_above, prepend=0)
    legitimate_below = legitimate_total - legitimate_at_or_above
    # Count in integers, doubled so each tie adds exactly one; a perfect ranking gives exactly 1.0.
    doubled_wins = 2 * int(np.dot(fraud_in_group, legitimate_below)) + int(
        np.dot(fraud_in_group, legitimate_in_group)
    )
    return doubled_wins / (2 * fraud_total * legitimate_total)


@dataclass(frozen=True, eq=False)
class PrecisionRecallCurve:
    """Precision and recall when flagging every row that scores at or above each threshold.

    There is one point per distinct score, highest first. The arrays are read-only.
    """

    thresholds: np.ndarray
    precision: np.ndarray
    recall: np.ndarray

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PrecisionRecallCurve):
            return NotImplemented
        return (
            np.array_equal(self.thresholds, other.thresholds)
            and np.array_equal(self.precision, other.precision)
            and np.array_equal(self.recall, other.recall)
        )

    __hash__ = None


def precision_recall_curve(labels: ArrayLike, scores: ArrayLike) -> PrecisionRecallCurve:
    """Return the precision-recall curve of scores, keeping tied scores at one threshold.

    Recall is undefined without a fraud row.
    """
    y, s = _labels_and_scores(labels, scores, "a precision-recall curve")
    thresholds, fraud_at_or_above, rows_at_or_above = _ranked_groups(y, s)
    fraud_total = fraud_at_or_above[-1]
    if fraud_total == 0:
        raise ValueError("a precision-recall curve is undefined without a fraud row")
    precision = fraud_at_or_above / rows_at_or_above
    recall = fraud_at_or_above / fraud_total
    for array in (thresholds, precision, recall):
        array.flags.writeable = False
    return PrecisionRecallCurve(thresholds=thresholds, precision=precision, recall=recall)


def labels_sha256(labels: ArrayLike) -> str:
    """Return the hex SHA-256 of labels stored as one byte per row, in row order.

    Two evaluations with the same hash scored the same labels in the same order, so this tells
    the validation partition apart from the test partition without storing either.
    """
    y = np.asarray(labels, dtype=np.float64)
    if y.ndim != 1:
        raise ValueError(f"labels must be 1-D, got shape {y.shape}")
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("labels must be 0 or 1")
    return hashlib.sha256(y.astype(np.uint8).tobytes()).hexdigest()


def wilson_interval(successes: int, trials: int) -> tuple[float, float]:
    """Return the 95% Wilson score interval for a proportion of successes in trials.

    With no trials the proportion could be anything, so the interval is (0.0, 1.0). The interval
    starts at exactly 0.0 when there are no successes and ends at exactly 1.0 when every trial
    succeeds.
    """
    if isinstance(successes, bool) or isinstance(trials, bool):
        raise TypeError("successes and trials must be integers, not booleans")
    k = operator.index(successes)
    n = operator.index(trials)
    if n < 0 or not 0 <= k <= n:
        raise ValueError(f"need 0 <= successes <= trials, got {k} and {n}")
    if n == 0:
        return 0.0, 1.0
    p = k / n
    z2 = _Z_95 * _Z_95
    denominator = 1 + z2 / n
    centre = (p + z2 / (2 * n)) / denominator
    half_width = _Z_95 * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denominator
    low = 0.0 if k == 0 else max(0.0, centre - half_width)
    high = 1.0 if k == n else min(1.0, centre + half_width)
    return low, high
