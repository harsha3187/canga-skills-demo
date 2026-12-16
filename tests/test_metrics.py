import math

import numpy as np
import pytest

from fraud_detection.metrics import average_precision


def test_matches_a_hand_computed_value():
    # Thresholds 0.8, 0.4, 0.35, 0.1 give (precision, recall) (1, 1/2), (1/2, 1/2), (2/3, 1),
    # (1/2, 1); AP = 1/2 * 1 + 1/2 * 2/3.
    assert average_precision([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(5 / 6)


def test_perfect_ranking_gives_one():
    assert average_precision(np.array([1, 1, 0, 0, 0]), np.array([9.0, 8.0, 3.0, 2.0, 1.0])) == 1.0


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
