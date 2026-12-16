import hashlib
import math

import numpy as np
import pytest

from fraud_detection.metrics import (
    average_precision,
    labels_sha256,
    precision_recall_curve,
    roc_auc,
    wilson_interval,
)

LARGEST = np.finfo(np.float64).max


def test_matches_a_hand_computed_value():
    # Thresholds 0.8, 0.4, 0.35, 0.1 give (precision, recall) (1, 1/2), (1/2, 1/2), (2/3, 1),
    # (1/2, 1); AP = 1/2 * 1 + 1/2 * 2/3.
    assert average_precision([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(5 / 6)


@pytest.mark.parametrize("fraud_rows", [2, 6, 52, 300])
def test_perfect_ranking_gives_exactly_one_with_or_without_tied_fraud_rows(fraud_rows):
    # Every fraud row first is AP 1.0. Early stopping counts only a strictly higher AP, so a
    # rounded 1.0000000000000002 would look better than a perfect model whose fraud rows tie.
    labels = np.array([1] * fraud_rows + [0] * 5)
    distinct = np.arange(labels.size, 0, -1.0)
    tied = np.concatenate([np.full(fraud_rows, 100.0), distinct[fraud_rows:]])

    assert average_precision(labels, distinct) == average_precision(labels, tied) == 1.0


@pytest.mark.parametrize("labels", [[1, 0], [0, 1]])
def test_a_tie_is_one_threshold_whatever_the_input_order(labels):
    assert average_precision(labels, [0.5, 0.5]) == pytest.approx(0.5)


@pytest.mark.parametrize("tied_labels", [(0, 1), (1, 0)])
def test_a_tie_in_the_middle_matches_a_hand_computed_value(tied_labels):
    labels = [1, *tied_labels, 0, 0, 1]
    scores = [0.9, 0.7, 0.7, 0.5, 0.3, 0.2]

    # Thresholds 0.9, 0.7, 0.2 add recall 1/3 each, at precision 1, 2/3 and 1/2.
    assert average_precision(labels, scores) == pytest.approx(1 / 3 + 2 / 9 + 1 / 6)


def test_large_scores_keep_their_order():
    assert average_precision([1, 0], [100.0, 90.0]) == 1.0


def test_tying_legitimate_rows_between_fraud_rows_leaves_ap_exactly_the_same():
    # Fraud rows stay at ranks 2, 5 and 8, so AP is (1/2 + 2/5 + 3/8) / 3 either way. Early
    # stopping counts only a strictly higher AP, so one ranking must give one AP to the last bit.
    labels = [0, 1, 0, 0, 1, 0, 0, 1]

    distinct = average_precision(labels, [8, 7, 6, 5, 4, 3, 2, 1])
    tied = average_precision(labels, [8, 7, 6, 6, 4, 3, 3, 1])

    assert distinct == tied == pytest.approx(0.425)


@pytest.mark.parametrize(
    ("labels", "scores", "message"),
    [
        ([0, 0], [0.1, 0.2], "without a fraud row"),
        ([0, 1], [0.1, math.nan], "finite"),
        ([0, 1], [0.1, math.inf], "finite"),
        ([0, 1, 1], [0.1, 0.2], "same length"),
        ([], [], "at least one row"),
        ([0, 2], [0.1, 0.2], "0 or 1"),
        ([[0, 1]], [[0.1, 0.2]], "1-D"),
    ],
)
def test_invalid_input_is_rejected(labels, scores, message):
    with pytest.raises(ValueError, match=message):
        average_precision(labels, scores)


def test_the_largest_and_smallest_floats_side_by_side_raise_no_overflow_warning():
    # Pytest turns warnings into errors, so subtracting these scores to find ties would fail.
    labels = [1, 0, 1, 0]
    scores = [LARGEST, -LARGEST, 0.0, -LARGEST]

    assert average_precision(labels, scores) == 1.0
    assert roc_auc(labels, scores) == 1.0
    assert precision_recall_curve(labels, scores).thresholds.tolist() == [LARGEST, 0.0, -LARGEST]


def test_roc_auc_matches_a_hand_computed_value():
    # Fraud 0.8 beats both legitimate rows; fraud 0.35 beats 0.1 but not 0.4: 3 of 4 pairs.
    assert roc_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == 0.75


def test_roc_auc_counts_a_tie_as_half_and_a_perfect_ranking_as_exactly_one():
    assert roc_auc([1, 0], [0.5, 0.5]) == 0.5
    # The 0.9 fraud row ties one legitimate row (half) and beats the other; the 0.7 one beats one.
    assert roc_auc([1, 0, 1, 0], [0.9, 0.9, 0.7, 0.1]) == 0.625
    assert roc_auc([1, 1, 0, 0, 0], [5.0, 4.0, 3.0, 2.0, 1.0]) == 1.0


@pytest.mark.parametrize("labels", [[0, 0], [1, 1]])
def test_roc_auc_needs_both_classes(labels):
    with pytest.raises(ValueError, match="one fraud row and one legitimate row"):
        roc_auc(labels, [0.1, 0.2])


def test_the_precision_recall_curve_has_one_point_per_distinct_score():
    curve = precision_recall_curve([1, 0, 1, 0, 0, 1], [0.9, 0.7, 0.7, 0.5, 0.3, 0.2])

    assert curve.thresholds.tolist() == [0.9, 0.7, 0.5, 0.3, 0.2]
    assert curve.precision.tolist() == pytest.approx([1, 2 / 3, 2 / 4, 2 / 5, 3 / 6])
    assert curve.recall.tolist() == pytest.approx([1 / 3, 2 / 3, 2 / 3, 2 / 3, 1])
    assert curve == precision_recall_curve([0, 1, 1, 0, 0, 1], [0.7, 0.9, 0.7, 0.5, 0.3, 0.2])
    with pytest.raises(ValueError, match="read-only"):
        curve.recall[0] = 0.0


def test_the_precision_recall_curve_needs_a_fraud_row():
    with pytest.raises(ValueError, match="without a fraud row"):
        precision_recall_curve([0, 0], [0.1, 0.2])


def test_the_labels_hash_is_the_sha256_of_one_byte_per_row_in_row_order():
    assert labels_sha256([1, 0, 0]) == hashlib.sha256(bytes([1, 0, 0])).hexdigest()
    assert labels_sha256(np.array([1.0, 0.0, 0.0])) == labels_sha256([1, 0, 0])
    assert labels_sha256([0, 1, 0]) != labels_sha256([1, 0, 0])


@pytest.mark.parametrize(("labels", "message"), [([0, 2], "0 or 1"), ([[0, 1]], "1-D")])
def test_the_labels_hash_rejects_invalid_labels(labels, message):
    with pytest.raises(ValueError, match=message):
        labels_sha256(labels)


def test_the_wilson_interval_matches_known_values():
    low, high = wilson_interval(5, 10)
    assert (low, high) == pytest.approx((0.236593, 0.763407), abs=1e-6)
    # With no successes the upper end is z^2 / (n + z^2).
    assert wilson_interval(0, 10) == (0.0, pytest.approx(3.841459 / 13.841459))
    assert wilson_interval(10, 10) == (pytest.approx(1 - 3.841459 / 13.841459), 1.0)
    assert wilson_interval(np.int64(3), np.int64(7)) == wilson_interval(3, 7)


def test_the_wilson_interval_with_no_trials_is_everything():
    assert wilson_interval(0, 0) == (0.0, 1.0)


@pytest.mark.parametrize(
    ("successes", "trials", "error"),
    [(3, 2, ValueError), (-1, 2, ValueError), (0, -1, ValueError), (True, 2, TypeError)],
)
def test_the_wilson_interval_rejects_impossible_counts(successes, trials, error):
    with pytest.raises(error):
        wilson_interval(successes, trials)
