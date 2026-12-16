"""Review thresholds at the agreed false alarm target, and every agreed metric at a threshold.

A payment is flagged for review when its score is at or above the threshold, where a higher score
means more likely fraud. The target (Decision #4) is at most 10 false alarms, legitimate payments
flagged, for every 10,000 payments scored, counting both classes.
"""

import math
import numbers
from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
from numpy.typing import ArrayLike

from fraud_detection.metrics import (
    PrecisionRecallCurve,
    _labels_and_scores,
    _ranked_groups,
    average_precision,
    labels_sha256,
    precision_recall_curve,
    roc_auc,
    wilson_interval,
)

FALSE_ALARM_TARGET_PER_10K = 10
RATE_BASE = 10_000
LARGEST_SCORE = float(np.finfo(np.float64).max)

Partition = Literal["validation", "test"]
PARTITIONS: tuple[Partition, ...] = get_args(Partition)


def _check_partition(partition: str) -> None:
    if partition not in PARTITIONS:
        raise ValueError(f"partition must be one of {PARTITIONS}, got {partition!r}")


def _both_classes(labels: ArrayLike, scores: ArrayLike, what: str) -> tuple[np.ndarray, np.ndarray]:
    y, s = _labels_and_scores(labels, scores, what)
    fraud_rows = int(y.sum())
    if fraud_rows == 0 or fraud_rows == y.size:
        raise ValueError(f"{what} needs at least one fraud row and one legitimate row")
    return y, s


def _rate_per_10k(false_alarms: int, rows: int) -> float:
    return RATE_BASE * false_alarms / rows


@dataclass(frozen=True)
class TargetCrossing:
    """The first tied group whose flags take false alarms over the target, with both sides of it."""

    threshold: float
    tied_rows: int
    tied_fraud_rows: int
    false_alarms_before: int
    false_alarms_after: int
    false_alarms_per_10k_before: float
    false_alarms_per_10k_after: float
    recall_before: float
    recall_after: float


@dataclass(frozen=True)
class ThresholdChoice:
    """The chosen review threshold, the crossing past the target if any, and the labels' hash."""

    threshold: float
    crossing: TargetCrossing | None
    labels_sha256: str


def choose_review_threshold(labels: ArrayLike, scores: ArrayLike) -> ThresholdChoice:
    """Return the threshold that catches the most fraud within the false alarm target.

    The candidates are "flag nothing", just above the top score, and each distinct score, so tied
    rows are always flagged together. Among the candidates within the target, the highest
    threshold with the most fraud caught wins, so equal recall goes to fewer false alarms. The
    largest float64 has nothing above it: rows scoring exactly that are always flagged, and if
    they alone break the target the threshold is that score and the evaluation reports the miss.
    """
    y, s = _both_classes(labels, scores, "a review threshold")
    group_scores, fraud_at_or_above, rows_at_or_above = _ranked_groups(y, s)
    rows = s.size
    fraud_total = int(fraud_at_or_above[-1])
    false_alarms_at_or_above = rows_at_or_above - fraud_at_or_above
    # Integers, so exactly 10 false alarms in 10,000 rows is within the target.
    within = RATE_BASE * false_alarms_at_or_above <= FALSE_ALARM_TARGET_PER_10K * rows

    top = float(group_scores[0])
    threshold, caught = None, -1
    if top < LARGEST_SCORE:
        threshold, caught = float(np.nextafter(top, np.inf)), 0
    # False alarms only grow as the threshold falls, so the groups within the target come first.
    fitting = int(np.count_nonzero(within))
    if fitting:
        most = int(fraud_at_or_above[fitting - 1])
        if most > caught:
            first_with_most = int(np.argmax(fraud_at_or_above[:fitting] == most))
            threshold = float(group_scores[first_with_most])
    if threshold is None:
        threshold = top

    crossing = None
    if fitting < group_scores.size:
        i = fitting
        rows_before = int(rows_at_or_above[i - 1]) if i else 0
        fraud_before = int(fraud_at_or_above[i - 1]) if i else 0
        false_alarms_before = rows_before - fraud_before
        false_alarms_after = int(false_alarms_at_or_above[i])
        crossing = TargetCrossing(
            threshold=float(group_scores[i]),
            tied_rows=int(rows_at_or_above[i]) - rows_before,
            tied_fraud_rows=int(fraud_at_or_above[i]) - fraud_before,
            false_alarms_before=false_alarms_before,
            false_alarms_after=false_alarms_after,
            false_alarms_per_10k_before=_rate_per_10k(false_alarms_before, rows),
            false_alarms_per_10k_after=_rate_per_10k(false_alarms_after, rows),
            recall_before=fraud_before / fraud_total,
            recall_after=int(fraud_at_or_above[i]) / fraud_total,
        )
    return ThresholdChoice(threshold=threshold, crossing=crossing, labels_sha256=labels_sha256(y))


@dataclass(frozen=True)
class Evaluation:
    """Every agreed metric for one partition's scores at one review threshold.

    Precision and F1 are 0 when nothing is flagged. Accuracy is descriptive only: with rare
    fraud, flagging nothing is already accurate. Intervals are 95% Wilson score intervals.
    """

    partition: Partition
    threshold: float
    labels_sha256: str
    rows: int
    fraud_rows: int
    legitimate_rows: int
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    precision: float
    recall: float
    f1: float
    accuracy: float
    average_precision: float
    roc_auc: float
    false_alarms_per_10k: float
    allowed_false_alarms: int
    excess_false_alarms: int
    target_met: bool
    recall_interval: tuple[float, float]
    precision_interval: tuple[float, float]
    false_alarms_per_10k_interval: tuple[float, float]
    pr_curve: PrecisionRecallCurve

    def __post_init__(self) -> None:
        _check_partition(self.partition)

    @property
    def false_alarms(self) -> int:
        """Legitimate payments flagged for review: the false positives."""
        return self.false_positives


def evaluate(
    labels: ArrayLike, scores: ArrayLike, threshold: float, *, partition: Partition
) -> Evaluation:
    """Return every agreed metric for scores flagged at `score >= threshold`."""
    _check_partition(partition)
    if isinstance(threshold, bool) or not isinstance(threshold, numbers.Real):
        raise TypeError(f"threshold must be a number, got {threshold!r}")
    threshold = float(threshold)
    if not math.isfinite(threshold):
        raise ValueError(f"threshold must be finite, got {threshold}")
    y, s = _both_classes(labels, scores, "an evaluation")

    fraud = y == 1.0
    flagged = s >= threshold
    rows = int(s.size)
    fraud_rows = int(np.count_nonzero(fraud))
    true_positives = int(np.count_nonzero(flagged & fraud))
    false_positives = int(np.count_nonzero(flagged & ~fraud))
    false_negatives = fraud_rows - true_positives
    true_negatives = rows - fraud_rows - false_positives
    flagged_rows = true_positives + false_positives
    allowed = rows * FALSE_ALARM_TARGET_PER_10K // RATE_BASE
    excess = max(0, false_positives - allowed)
    rate_low, rate_high = wilson_interval(false_positives, rows)
    return Evaluation(
        partition=partition,
        threshold=threshold,
        labels_sha256=labels_sha256(y),
        rows=rows,
        fraud_rows=fraud_rows,
        legitimate_rows=rows - fraud_rows,
        true_positives=true_positives,
        false_positives=false_positives,
        true_negatives=true_negatives,
        false_negatives=false_negatives,
        precision=true_positives / flagged_rows if flagged_rows else 0.0,
        recall=true_positives / fraud_rows,
        f1=2 * true_positives / (2 * true_positives + false_positives + false_negatives),
        accuracy=(true_positives + true_negatives) / rows,
        average_precision=average_precision(y, s),
        roc_auc=roc_auc(y, s),
        false_alarms_per_10k=_rate_per_10k(false_positives, rows),
        allowed_false_alarms=allowed,
        excess_false_alarms=excess,
        target_met=excess == 0,
        recall_interval=wilson_interval(true_positives, fraud_rows),
        precision_interval=wilson_interval(true_positives, flagged_rows),
        false_alarms_per_10k_interval=(RATE_BASE * rate_low, RATE_BASE * rate_high),
        pr_curve=precision_recall_curve(y, s),
    )
