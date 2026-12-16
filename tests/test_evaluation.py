import math

import numpy as np
import pytest

from fraud_detection.evaluation import (
    LARGEST_SCORE,
    RATE_BASE,
    choose_review_threshold,
    evaluate,
)
from fraud_detection.metrics import wilson_interval
from fraud_detection.synthetic import FEATURE_COLUMNS, LABEL_COLUMN, make_transactions


def scored_rows(groups, total_rows):
    """Labels and scores from (score, legitimate rows, fraud rows) groups, padded with legitimate
    rows scoring -1.0 up to total_rows."""
    labels, scores = [], []
    for score, legitimate, fraud in groups:
        labels += [0] * legitimate + [1] * fraud
        scores += [score] * (legitimate + fraud)
    padding = total_rows - len(labels)
    return np.array(labels + [0] * padding), np.array(scores + [-1.0] * padding)


def test_exactly_10_false_alarms_in_10000_payments_meets_the_target_and_11_does_not():
    # Legitimate and fraud rows alternate, so each step down adds one false alarm or one catch.
    groups = []
    for k in range(20):
        groups += [(100.0 - 2 * k, 1, 0), (99.0 - 2 * k, 0, 1)]
    labels, scores = scored_rows(groups, 10_000)

    choice = choose_review_threshold(labels, scores)

    assert choice.threshold == 81.0
    at_choice = evaluate(labels, scores, choice.threshold, partition="validation")
    assert (at_choice.false_positives, at_choice.true_positives) == (10, 10)
    assert at_choice.false_alarms_per_10k == 10.0
    assert at_choice.target_met
    crossing = choice.crossing
    assert crossing.threshold == 80.0
    assert (crossing.tied_rows, crossing.tied_fraud_rows) == (1, 0)
    assert (crossing.false_alarms_before, crossing.false_alarms_after) == (10, 11)
    assert crossing.false_alarms_per_10k_before == 10.0
    assert crossing.false_alarms_per_10k_after == 11.0
    assert crossing.recall_before == crossing.recall_after == 0.5
    one_more = evaluate(labels, scores, crossing.threshold, partition="validation")
    assert (one_more.target_met, one_more.excess_false_alarms) == (False, 1)


def test_the_rate_counts_every_payment_not_only_legitimate_ones():
    # 10 false alarms among 9,000 legitimate rows would be 11.1 per 10,000 legitimate payments.
    labels, scores = scored_rows([(1.0, 10, 1_000)], 10_000)

    choice = choose_review_threshold(labels, scores)
    evaluation = evaluate(labels, scores, choice.threshold, partition="validation")

    assert choice.threshold == 1.0
    assert evaluation.false_alarms == 10
    assert evaluation.false_alarms_per_10k == 10.0
    assert RATE_BASE * evaluation.false_alarms / evaluation.legitimate_rows > 11
    assert (evaluation.allowed_false_alarms, evaluation.target_met) == (10, True)


def test_once_all_fraud_is_caught_spare_room_under_the_target_is_not_spent():
    lower_legitimate = [(score, 1, 0) for score in (4.0, 3.0, 2.0, 1.0, 0.5, 0.25, 0.1)]
    groups = [(10.0, 0, 2), (9.0, 1, 0), (8.0, 1, 0), (7.0, 1, 0), (6.0, 1, 0), (5.0, 0, 1)]
    labels, scores = scored_rows(groups + lower_legitimate, 10_000)

    choice = choose_review_threshold(labels, scores)
    evaluation = evaluate(labels, scores, choice.threshold, partition="validation")

    assert choice.threshold == 5.0
    assert (evaluation.true_positives, evaluation.false_positives, evaluation.recall) == (3, 4, 1.0)
    # The crossing is the jump from 10 to 11 false alarms, not from the chosen 4.
    assert choice.crossing.threshold == 0.1
    assert (choice.crossing.false_alarms_before, choice.crossing.false_alarms_after) == (10, 11)


def test_flagging_nothing_beats_flagging_a_lone_legitimate_row():
    # One false alarm in 1,000 rows fits the target; the next group takes it to two.
    labels, scores = scored_rows([(3.0, 1, 0), (2.0, 1, 1)], 1_000)

    choice = choose_review_threshold(labels, scores)
    evaluation = evaluate(labels, scores, choice.threshold, partition="validation")

    assert choice.threshold == np.nextafter(3.0, np.inf)
    assert (evaluation.true_positives, evaluation.false_positives) == (0, 0)
    assert (evaluation.precision, evaluation.f1, evaluation.recall) == (0.0, 0.0, 0.0)
    assert evaluation.precision_interval == (0.0, 1.0)
    assert evaluation.target_met
    crossing = choice.crossing
    assert (crossing.threshold, crossing.tied_rows, crossing.tied_fraud_rows) == (2.0, 2, 1)
    assert (crossing.false_alarms_before, crossing.false_alarms_after) == (1, 2)
    assert crossing.false_alarms_per_10k_before == 10.0
    assert crossing.false_alarms_per_10k_after == 20.0
    assert (crossing.recall_before, crossing.recall_after) == (0.0, 1.0)


def test_a_tied_group_that_straddles_the_target_is_never_split_whatever_the_row_order():
    legitimate_steps = [(float(score), 1, 0) for score in range(9, 2, -1)]
    groups = [(10.0, 0, 5), *legitimate_steps, (2.0, 1, 1), (1.0, 3, 2)]
    labels, scores = scored_rows(groups, 10_000)
    order = np.random.default_rng(0).permutation(labels.size)

    choice = choose_review_threshold(labels, scores)
    shuffled = choose_review_threshold(labels[order], scores[order])

    # Flagging the tied group at 1.0 takes false alarms from 8 to 11, so it stays unflagged.
    assert choice.threshold == shuffled.threshold == 2.0
    assert choice.crossing == shuffled.crossing
    crossing = choice.crossing
    assert (crossing.threshold, crossing.tied_rows, crossing.tied_fraud_rows) == (1.0, 5, 2)
    assert (crossing.false_alarms_before, crossing.false_alarms_after) == (8, 11)
    assert (crossing.recall_before, crossing.recall_after) == (6 / 8, 1.0)


def test_when_the_top_group_alone_breaks_the_target_nothing_is_flagged():
    labels, scores = scored_rows([(5.0, 2, 1)], 1_000)

    choice = choose_review_threshold(labels, scores)
    evaluation = evaluate(labels, scores, choice.threshold, partition="validation")

    assert choice.threshold > 5.0
    assert (evaluation.recall, evaluation.false_positives, evaluation.target_met) == (0.0, 0, True)
    assert choice.crossing.threshold == 5.0
    assert (choice.crossing.false_alarms_before, choice.crossing.false_alarms_after) == (0, 2)


def test_rows_at_the_largest_float_are_always_flagged_and_the_miss_is_reported():
    # An autoencoder row whose reconstruction overflows scores exactly the largest float64.
    labels, scores = scored_rows([(LARGEST_SCORE, 2, 1), (-LARGEST_SCORE, 1, 0)], 1_000)

    choice = choose_review_threshold(labels, scores)
    evaluation = evaluate(labels, scores, choice.threshold, partition="validation")

    assert choice.threshold == LARGEST_SCORE
    assert choice.crossing.threshold == LARGEST_SCORE
    assert (evaluation.true_positives, evaluation.false_positives) == (1, 2)
    assert (evaluation.allowed_false_alarms, evaluation.excess_false_alarms) == (1, 1)
    assert not evaluation.target_met


def test_a_frozen_threshold_that_lets_too_many_false_alarms_through_on_test_reports_the_miss():
    labels, scores = scored_rows([(1.0, 3, 7), (0.0, 0, 3)], 2_000)

    evaluation = evaluate(labels, scores, 0.5, partition="test")

    assert evaluation.partition == "test"
    confusion = (
        evaluation.true_positives,
        evaluation.false_positives,
        evaluation.true_negatives,
        evaluation.false_negatives,
    )
    assert confusion == (7, 3, 1_987, 3)
    assert evaluation.rows == 2_000
    assert (evaluation.fraud_rows, evaluation.legitimate_rows) == (10, 1_990)
    assert evaluation.precision == evaluation.recall == evaluation.f1 == pytest.approx(0.7)
    assert evaluation.accuracy == pytest.approx(0.997)
    assert evaluation.false_alarms_per_10k == 15.0
    assert (evaluation.allowed_false_alarms, evaluation.excess_false_alarms) == (2, 1)
    assert not evaluation.target_met
    assert evaluation.recall_interval == evaluation.precision_interval == wilson_interval(7, 10)
    low, high = wilson_interval(3, 2_000)
    assert evaluation.false_alarms_per_10k_interval == (RATE_BASE * low, RATE_BASE * high)
    assert 0.5 < evaluation.average_precision < 1.0
    assert 0.5 < evaluation.roc_auc < 1.0
    assert evaluation.pr_curve.thresholds.tolist() == [1.0, 0.0, -1.0]


def test_the_choice_matches_a_brute_force_search_on_synthetic_transactions():
    rows = make_transactions(4_000, fraud_count=40, seed=7)
    labels = np.array([row[LABEL_COLUMN] for row in rows])
    features = np.array([[row[column] for column in FEATURE_COLUMNS] for row in rows])
    # Rounding makes plenty of ties, including ties between fraud and legitimate rows.
    scores = np.round(features[:, 1:29].sum(axis=1) / 4)

    choice = choose_review_threshold(labels, scores)

    candidates = [np.nextafter(scores.max(), np.inf), *np.unique(scores)]
    within = []
    for threshold in candidates:
        flagged = scores >= threshold
        false_alarms = int(np.sum(flagged & (labels == 0)))
        if RATE_BASE * false_alarms <= 10 * labels.size:
            within.append((int(np.sum(flagged & (labels == 1))), threshold))
    best_caught = max(caught for caught, _ in within)
    expected = max(threshold for caught, threshold in within if caught == best_caught)
    assert choice.threshold == expected
    assert evaluate(labels, scores, choice.threshold, partition="validation").target_met


@pytest.mark.parametrize("labels", [[0, 0, 0], [1, 1, 1]])
def test_threshold_choice_and_evaluation_need_both_classes(labels):
    scores = [0.3, 0.2, 0.1]
    with pytest.raises(ValueError, match="one fraud row and one legitimate row"):
        choose_review_threshold(labels, scores)
    with pytest.raises(ValueError, match="one fraud row and one legitimate row"):
        evaluate(labels, scores, 0.2, partition="validation")


@pytest.mark.parametrize(
    ("threshold", "partition", "error"),
    [
        (math.inf, "validation", ValueError),
        (math.nan, "validation", ValueError),
        (True, "validation", TypeError),
        ("0.5", "validation", TypeError),
        (0.5, "train", ValueError),
    ],
)
def test_evaluation_rejects_a_bad_threshold_or_partition(threshold, partition, error):
    with pytest.raises(error):
        evaluate([0, 1], [0.1, 0.9], threshold, partition=partition)
