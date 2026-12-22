import dataclasses
import itertools

import numpy as np
import pytest

from fraud_detection import selection
from fraud_detection.evaluation import LARGEST_SCORE, evaluate
from fraud_detection.selection import (
    FinalistRanking,
    PartitionRows,
    Refusals,
    Scorer,
    Spread,
    TestResult,
    evaluate_winner_on_test,
    rank_finalists,
    rank_runs,
    score_validation,
    summarize_finalist,
)

ROWS = 10_000
FRAUD = 100
LABELS = np.array([1] * FRAUD + [0] * (ROWS - FRAUD))
FEATURES = np.zeros((ROWS, 2))
VALIDATION = PartitionRows(
    partition="validation", split="split-1", row_ids=np.arange(ROWS), labels=LABELS
)
# Disjoint rows whose labels happen to equal the validation labels.
TEST = PartitionRows(
    partition="test", split="split-1", row_ids=np.arange(ROWS, 2 * ROWS), labels=LABELS
)


def scores_for(caught, false_alarms=0, rest=7.0, threshold=10.0):
    """Validation scores whose chosen threshold catches `caught` fraud with `false_alarms`.

    Eleven legitimate rows at 8.0 would break the target, so the remaining fraud at `rest` is
    never flagged; a lower `rest` gives a lower average precision with the same counts. Any
    `threshold` between 8.0 and 10.5 keeps the rows in the same order, so only the threshold moves.
    """
    scores = np.zeros(ROWS)
    scores[:caught] = threshold
    scores[caught:FRAUD] = rest
    scores[FRAUD : FRAUD + false_alarms] = 10.5
    scores[FRAUD + false_alarms : FRAUD + false_alarms + 11] = 8.0
    return scores


def overflowing(caught, false_alarms):
    """Scores whose `caught` fraud and `false_alarms` legitimate rows score the largest float64.

    Those rows are always flagged (D-22), so more than 10 false alarms in 10,000 rows miss the
    target whatever the threshold, as an autoencoder whose reconstructions overflow would.
    """
    scores = np.zeros(ROWS)
    scores[:caught] = LARGEST_SCORE
    scores[FRAUD : FRAUD + false_alarms] = LARGEST_SCORE
    return scores


def ticking_clock(step):
    ticks = itertools.count(0.0, step)
    return lambda: next(ticks)


class CountingScore:
    def __init__(self, scores):
        self.scores = scores
        self.calls = 0

    def __call__(self, features):
        self.calls += 1
        return self.scores


def make_run(
    approach="mlp",
    seed=0,
    caught=50,
    false_alarms=0,
    rest=7.0,
    seconds=1.0,
    rows=VALIDATION,
    params=None,
    threshold=10.0,
    scores=None,
):
    if scores is None:
        scores = scores_for(caught, false_alarms, rest, threshold)
    scorer = Scorer(f"{approach}-seed-{seed}", "logit", CountingScore(scores))
    return score_validation(
        approach=approach,
        seed=seed,
        scorer=scorer,
        features=FEATURES,
        feature_row_ids=rows.row_ids,
        rows=rows,
        params={"hidden_units": 64} if params is None else params,
        versions={"input": "manifest-1", "code": "abc123"},
        clock=ticking_clock(seconds),
    )


def make_finalist(approach, caught_by_seed, seeds=(0, 1, 2), thresholds=(10.0, 10.0, 10.0)):
    return summarize_finalist(
        make_run(approach, seed, caught=caught, threshold=threshold)
        for seed, caught, threshold in zip(seeds, caught_by_seed, thresholds, strict=True)
    )


def make_ranking(cnn_thresholds):
    # The mlp has the best seed and the higher mean; the cnn has the better median. The cnn's seeds,
    # best first, pick their own thresholds from `cnn_thresholds`.
    return rank_finalists(
        [
            make_finalist("mlp", (90, 60, 60)),
            make_finalist("cnn", (70, 70, 50), thresholds=cnn_thresholds),
        ]
    )


@pytest.fixture(scope="module")
def ranking():
    # The median seed's threshold (10.25) is neither the best seed's nor the mlp's 10.0.
    return make_ranking((9.0, 10.25, 9.5))


def test_runs_rank_by_fraud_caught_then_false_alarms_ap_time_name_and_seed_in_any_input_order():
    expected = [
        make_run("mlp", 3, caught=60, false_alarms=5),  # most fraud caught, despite false alarms
        make_run("cnn", 0),
        make_run("cnn", 1),
        make_run("mlp", 0),
        make_run("mlp", 1, seconds=2.0),
        make_run("mlp", 2, rest=-1.0),  # lower AP
        make_run("mlp", 4, false_alarms=2),  # more false alarms, though a higher AP than the last
    ]
    assert expected[-1].evaluation.average_precision > expected[-2].evaluation.average_precision
    assert expected[4].scoring_seconds == 2.0

    for order in itertools.permutations(expected):
        assert rank_runs(order) == tuple(expected)


def test_ranking_refuses_a_rerun_beside_the_run_it_repeats():
    with pytest.raises(ValueError, match="share an approach and seed"):
        rank_runs([make_run("mlp", 0), make_run("mlp", 0, caught=40)])


def test_ranking_refuses_runs_on_other_validation_rows_even_with_the_same_labels():
    other_ids = np.arange(ROWS)
    other_ids[-1] = 5 * ROWS
    other = PartitionRows(partition="validation", split="split-1", row_ids=other_ids, labels=LABELS)
    assert other.labels_sha256 == VALIDATION.labels_sha256

    with pytest.raises(ValueError, match="same validation rows"):
        rank_runs([make_run("mlp", 0), make_run("mlp", 1, rows=other)])


def test_the_median_seed_is_the_middle_run_by_the_whole_ranking_order():
    two_eighties = summarize_finalist(
        [
            make_run("mlp", 0, caught=90),
            make_run("mlp", 1, caught=80, false_alarms=1),
            make_run("mlp", 2, caught=80),
        ]
    )
    two_nineties = summarize_finalist(
        [
            make_run("mlp", 0, caught=90),
            make_run("mlp", 1, caught=90, false_alarms=1),
            make_run("mlp", 2, caught=80),
        ]
    )

    # The better of the two 80s, and the worse of the two 90s.
    assert two_eighties.median_run.seed == 2
    assert two_nineties.median_run.seed == 1
    assert two_eighties.seeds == (0, 1, 2)
    assert two_eighties.recall == Spread(minimum=0.8, median=0.8, maximum=0.9)
    assert two_eighties.false_alarms_per_10k == Spread(minimum=0.0, median=0.0, maximum=1.0)
    assert two_eighties.scoring_seconds == Spread(minimum=1.0, median=1.0, maximum=1.0)


def test_finalists_rank_by_their_median_run_not_their_best_seed_or_mean(ranking):
    assert [finalist.approach for finalist in ranking.finalists] == ["cnn", "mlp"]
    assert ranking.winner.median_run.model_version == "cnn-seed-1"
    reversed_input = rank_finalists(reversed(ranking.finalists))
    assert reversed_input == ranking
    assert ranking.target_met


def test_a_run_that_misses_the_target_ranks_below_every_run_that_meets_it_in_any_input_order():
    expected = [
        make_run("mlp", 0, caught=50),
        make_run("mlp", 1, caught=40, false_alarms=5),
        # Every fraud row caught, at 15 false alarms per 10,000 where 10 are allowed.
        make_run("ae", 0, scores=overflowing(FRAUD, 15)),
        # Among the misses the Decision #10 order holds: more fraud caught, then fewer false alarms.
        make_run("ae", 1, scores=overflowing(90, 11)),
        make_run("ae", 2, scores=overflowing(90, 12)),
    ]
    assert [run.evaluation.target_met for run in expected] == [True, True, False, False, False]
    assert expected[2].evaluation.recall == 1.0

    for order in itertools.permutations(expected):
        assert rank_runs(order) == tuple(expected)


def test_a_finalist_that_misses_the_target_loses_to_one_that_meets_it_despite_higher_recall():
    # The example in #48: the autoencoder's overflowing rows catch every fraud row, but with 15
    # false alarms per 10,000; the mlp catches 95 of 100 with none.
    autoencoder = summarize_finalist(
        make_run("ae", seed, scores=overflowing(FRAUD, 15)) for seed in (0, 1, 2)
    )
    mlp = make_finalist("mlp", (95, 95, 95))
    assert autoencoder.median_run.evaluation.recall > mlp.median_run.evaluation.recall

    ranking = rank_finalists([autoencoder, mlp])

    assert [finalist.approach for finalist in ranking.finalists] == ["mlp", "ae"]
    assert ranking.target_met
    with pytest.raises(ValueError, match="ranking order"):
        FinalistRanking((autoencoder, mlp))


def test_when_no_finalist_meets_the_target_the_best_miss_still_wins_and_the_ranking_says_so():
    cnn = summarize_finalist(
        make_run("cnn", seed, scores=overflowing(90, 11)) for seed in (0, 1, 2)
    )
    autoencoder = summarize_finalist(
        make_run("ae", seed, scores=overflowing(FRAUD, 15)) for seed in (0, 1, 2)
    )

    ranking = rank_finalists([cnn, autoencoder])

    # By the Decision #10 order, more fraud caught wins over fewer false alarms.
    assert [finalist.approach for finalist in ranking.finalists] == ["ae", "cnn"]
    assert not ranking.target_met


def test_a_seed_that_misses_the_target_is_the_median_run_only_when_two_of_the_three_miss():
    one_miss = summarize_finalist(
        [
            make_run("ae", 0, scores=overflowing(FRAUD, 15)),
            make_run("ae", 1, caught=50),
            make_run("ae", 2, caught=40),
        ]
    )
    two_misses = summarize_finalist(
        [
            make_run("ae", 0, scores=overflowing(FRAUD, 15)),
            make_run("ae", 1, scores=overflowing(90, 11)),
            make_run("ae", 2, caught=40),
        ]
    )

    assert [run.seed for run in one_miss.runs] == [1, 2, 0]
    assert one_miss.median_run.evaluation.target_met
    assert [run.seed for run in two_misses.runs] == [2, 0, 1]
    assert not two_misses.median_run.evaluation.target_met


def test_a_run_must_be_built_from_the_validation_partition():
    run = make_run()
    scores = scores_for(50)
    threshold = run.threshold_choice.threshold

    with pytest.raises(ValueError, match="rows record must be of the validation partition"):
        dataclasses.replace(run, validation_rows=TEST)
    with pytest.raises(ValueError, match="evaluation must be of the validation partition"):
        dataclasses.replace(run, evaluation=evaluate(LABELS, scores, threshold, partition="test"))
    with pytest.raises(ValueError, match="must use the rows record's labels"):
        dataclasses.replace(
            run, evaluation=evaluate(LABELS[::-1], scores, threshold, partition="validation")
        )
    with pytest.raises(ValueError, match="at the chosen threshold"):
        dataclasses.replace(run, evaluation=evaluate(LABELS, scores, 8.0, partition="validation"))


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"seed": -1}, "seed must be"),
        ({"seed": 2**32}, "seed must be"),
        ({"seed": True}, "seed must be"),
        ({"approach": ".."}, "approach must be"),
        ({"approach": "mlp/../x"}, "approach must be"),
        ({"score_kind": ""}, "score_kind must be"),
        ({"model_version": ""}, "model_version must be"),
        ({"params": {"seed": 1}}, "reserved"),
        ({"params": {"version_code": "x"}}, "reserved"),
        ({"params": {"layers": [64, 32]}}, "string, number or bool"),
        ({"params": {"config": "x" * 6_001}}, "at most 6000 characters"),
        ({"versions": {"input": "m" * 6_001}}, "at most 6000 characters"),
        ({"versions": {"code": "abc123"}}, "input data version"),
        ({"versions": {"input": "m", "model": "x"}}, "comes from the scorer"),
        ({"scoring_seconds": -1.0}, "finite and not negative"),
        ({"scoring_seconds": float("nan")}, "finite and not negative"),
    ],
)
def test_a_run_refuses_fields_that_would_break_ranking_or_reporting(change, match):
    with pytest.raises((ValueError, TypeError), match=match):
        dataclasses.replace(make_run(), **change)


def test_a_finalist_is_three_seeds_of_one_approach_with_the_same_params():
    with pytest.raises(ValueError, match="share an approach and seed"):
        summarize_finalist([make_run("mlp", 0), make_run("mlp", 0, caught=40), make_run("mlp", 2)])
    with pytest.raises(ValueError, match="share their params"):
        summarize_finalist(
            [
                make_run("mlp", 0),
                make_run("mlp", 1),
                make_run("mlp", 2, params={"hidden_units": 32}),
            ]
        )
    with pytest.raises(ValueError, match="one approach"):
        summarize_finalist([make_run("mlp", 0), make_run("mlp", 1), make_run("cnn", 2)])
    with pytest.raises(ValueError, match="exactly three"):
        summarize_finalist([make_run("mlp", 0), make_run("mlp", 1)])
    with pytest.raises(ValueError, match="code version"):
        summarize_finalist(
            [
                make_run("mlp", 0),
                make_run("mlp", 1),
                dataclasses.replace(
                    make_run("mlp", 2), versions={"input": "manifest-1", "code": "def456"}
                ),
            ]
        )


def test_a_ranking_needs_one_seed_set_distinct_approaches_and_ranking_order(ranking):
    with pytest.raises(ValueError, match="same seeds"):
        rank_finalists(
            [make_finalist("mlp", (90, 60, 60)), make_finalist("cnn", (70, 70, 50), (0, 1, 3))]
        )
    with pytest.raises(ValueError, match="only once"):
        rank_finalists([ranking.winner, ranking.winner])
    with pytest.raises(ValueError, match="ranking order"):
        FinalistRanking(tuple(reversed(ranking.finalists)))
    other_code = summarize_finalist(
        dataclasses.replace(run, versions={"input": "manifest-1", "code": "def456"})
        for run in make_finalist("cnn", (70, 70, 50)).runs
    )
    with pytest.raises(ValueError, match="same code version"):
        rank_finalists([make_finalist("mlp", (90, 60, 60)), other_code])


@pytest.mark.parametrize(
    ("seed_thresholds", "frozen", "caught"),
    [
        # Best, median and worst seed. The median seed's threshold is the highest of the three, then
        # the lowest, so freezing the highest, the lowest or the middle one fails a case.
        ((9.0, 10.25, 9.5), 10.25, 60),
        ((10.25, 9.0, 9.5), 9.0, 90),
    ],
    ids=["median-seed-highest", "median-seed-lowest"],
)
def test_the_winner_is_scored_once_on_test_at_its_frozen_threshold_and_a_miss_is_reported(
    seed_thresholds, frozen, caught
):
    ranking = make_ranking(seed_thresholds)
    assert [run.threshold_choice.threshold for run in ranking.winner.runs] == list(seed_thresholds)
    # On test every threshold lets 12 false alarms through, two more than 10,000 rows allow, and
    # catches a different number of fraud: 10.25 catches 60, the mlp's 10.0 70, 9.5 80 and 9.0 90.
    test_scores = np.zeros(ROWS)
    test_scores[:60] = 10.25
    test_scores[60:70] = 10.0
    test_scores[70:80] = 9.5
    test_scores[80:90] = 9.0
    test_scores[FRAUD : FRAUD + 12] = 11.0
    score = CountingScore(test_scores)

    result = evaluate_winner_on_test(
        ranking,
        scorer=Scorer("cnn-seed-1", "logit", score),
        features=FEATURES,
        feature_row_ids=TEST.row_ids,
        rows=TEST,
    )

    assert score.calls == 1
    assert (result.approach, result.seed, result.threshold) == ("cnn", 1, frozen)
    assert result.frozen is ranking.winner.median_run
    evaluation = result.evaluation
    assert (evaluation.partition, evaluation.threshold) == ("test", frozen)
    assert (evaluation.true_positives, evaluation.false_negatives) == (caught, FRAUD - caught)
    assert (evaluation.false_positives, evaluation.excess_false_alarms) == (12, 2)
    assert not evaluation.target_met


def _shares_a_validation_row():
    ids = np.arange(ROWS, 2 * ROWS)
    ids[-1] = 0
    return PartitionRows(partition="test", split="split-1", row_ids=ids, labels=LABELS)


@pytest.mark.parametrize(
    ("version", "kind", "rows", "feature_ids", "match"),
    [
        ("cnn-seed-0", "logit", TEST, None, "winner's median checkpoint"),
        ("mlp-seed-1", "logit", TEST, None, "winner's median checkpoint"),
        ("cnn-seed-1", "reconstruction_error", TEST, None, "winner's median checkpoint"),
        ("cnn-seed-1", "logit", VALIDATION, None, "test partition only"),
        (
            "cnn-seed-1",
            "logit",
            PartitionRows(partition="test", split="split-2", row_ids=TEST.row_ids, labels=LABELS),
            None,
            "from split 'split-1'",
        ),
        ("cnn-seed-1", "logit", _shares_a_validation_row(), None, "share a row ID"),
        ("cnn-seed-1", "logit", TEST, TEST.row_ids[::-1], "same order"),
    ],
)
def test_a_refused_test_request_never_scores_the_test_rows(
    ranking, version, kind, rows, feature_ids, match
):
    score = CountingScore(np.zeros(ROWS))

    with pytest.raises(ValueError, match=match):
        evaluate_winner_on_test(
            ranking,
            scorer=Scorer(version, kind, score),
            features=FEATURES,
            feature_row_ids=rows.row_ids if feature_ids is None else feature_ids,
            rows=rows,
        )
    assert score.calls == 0


def test_a_test_result_is_issued_only_by_evaluate_winner_on_test(ranking):
    result = evaluate_winner_on_test(
        ranking,
        scorer=Scorer("cnn-seed-1", "logit", CountingScore(np.zeros(ROWS))),
        features=FEATURES,
        feature_row_ids=TEST.row_ids,
        rows=TEST,
    )
    fields = {
        "ranking": ranking,
        "model_version": "cnn-seed-1",
        "score_kind": "logit",
        "test_rows": TEST,
        "evaluation": result.evaluation,
        "refusals": result.refusals,
    }

    with pytest.raises(ValueError, match="issued only by"):
        TestResult(**fields)
    with pytest.raises(ValueError, match="issued only by"):
        dataclasses.replace(result, evaluation=result.evaluation)
    # Even holding the token, a test-tuned threshold, another seed's threshold, a claim of
    # another checkpoint or a refused row the evaluation did not flag is refused.
    retuned = evaluate(LABELS, np.zeros(ROWS), 0.0, partition="test")
    with pytest.raises(ValueError, match="frozen threshold"):
        TestResult(**{**fields, "evaluation": retuned}, _issued_by=selection._ISSUE)
    best_seeds = evaluate(LABELS, np.zeros(ROWS), 9.0, partition="test")
    with pytest.raises(ValueError, match="frozen threshold"):
        TestResult(**{**fields, "evaluation": best_seeds}, _issued_by=selection._ISSUE)
    with pytest.raises(ValueError, match="winner's median checkpoint"):
        TestResult(**{**fields, "model_version": "mlp-seed-1"}, _issued_by=selection._ISSUE)
    unflagged = Refusals(1, 1, 0, {"V1 is too far out": 1})
    with pytest.raises(ValueError, match="counted as flagged"):
        TestResult(**{**fields, "refusals": unflagged}, _issued_by=selection._ISSUE)


class Refusing:
    """A scorer's `refused`: one reason or None per row, counting its calls."""

    def __init__(self, reasons):
        self.reasons = [None] * ROWS
        self.reasons[: len(reasons)] = reasons
        self.calls = 0

    def at(self, position, reason):
        self.reasons[position] = reason
        return self

    def __call__(self, features):
        self.calls += 1
        return self.reasons


def score_refusing(refused, scores=None):
    """Validate 50 of 100 fraud caught at 10.0 and 2 false alarms at 10.5.

    Without `scores`, every row a `Refusing` refuses scores LARGEST_SCORE, as it must (#129).
    """
    if scores is None:
        scores = scores_for(50, 2)
        if isinstance(refused, Refusing):
            scores[[reason is not None for reason in refused.reasons]] = LARGEST_SCORE
    return score_validation(
        approach="mlp",
        seed=0,
        scorer=Scorer("mlp-seed-0", "logit", CountingScore(scores), refused),
        features=FEATURES,
        feature_row_ids=VALIDATION.row_ids,
        rows=VALIDATION,
        params={},
        versions={"input": "manifest-1"},
    )


def test_refused_rows_are_counted_once_by_class_and_by_reason():
    refused = Refusing(["V1 is too far out"] * 2).at(FRAUD, "Amount is too large")

    run = score_refusing(refused)

    assert refused.calls == 1
    assert (run.refusals.rows, run.refusals.fraud, run.refusals.legitimate) == (3, 2, 1)
    assert dict(run.refusals.reasons) == {"Amount is too large": 1, "V1 is too far out": 2}
    assert list(run.refusals.reasons) == sorted(run.refusals.reasons)
    with pytest.raises(TypeError):
        run.refusals.reasons["V2"] = 1
    assert score_refusing(None).refusals == Refusals()


@pytest.mark.parametrize(
    ("refused", "match"),
    [
        # A refused fraud row the threshold misses and a refused legitimate row scored 0.0.
        (Refusing([]).at(FRAUD - 1, "V1 is too far out"), "must score LARGEST_SCORE"),
        (Refusing(["V1 is too far out"]).at(FRAUD + 2, "V2"), "must score LARGEST_SCORE"),
        (lambda _: [None] * (ROWS - 1), "one refusal reason or None per row"),
        (lambda _: [""] * ROWS, "one refusal reason or None per row"),
        (lambda _: [False] * ROWS, "one refusal reason or None per row"),
    ],
)
def test_a_refused_row_must_score_the_largest_score_and_be_named_by_a_reason(refused, match):
    with pytest.raises(ValueError, match=match):
        score_refusing(refused, scores=scores_for(50, 2))


def test_a_refused_row_scored_above_the_threshold_is_refused_before_a_threshold_or_metric(
    ranking, monkeypatch
):
    calls = []
    for name in ("choose_review_threshold", "evaluate"):
        real = getattr(selection, name)
        monkeypatch.setattr(
            selection,
            name,
            lambda *a, _real=real, _name=name, **k: calls.append(_name) or _real(*a, **k),
        )
    refused = Refusing([]).at(FRAUD, "Amount is too large")
    # A legitimate row scored 10.5 is above both the validation threshold 10.0 and the frozen 10.25.
    test_scores = np.zeros(ROWS)
    test_scores[FRAUD] = 10.5

    def on_test():
        return evaluate_winner_on_test(
            ranking,
            scorer=Scorer("cnn-seed-1", "logit", CountingScore(test_scores), refused),
            features=FEATURES,
            feature_row_ids=TEST.row_ids,
            rows=TEST,
        )

    with pytest.raises(ValueError, match="must score LARGEST_SCORE"):
        score_refusing(refused, scores=scores_for(50, 2))
    with pytest.raises(ValueError, match="must score LARGEST_SCORE"):
        on_test()
    assert calls == []

    test_scores[FRAUD] = LARGEST_SCORE
    run, result = score_refusing(refused), on_test()
    assert run.refusals == result.refusals == Refusals(1, 0, 1, {"Amount is too large": 1})
    assert (run.evaluation.false_positives, result.evaluation.false_positives) == (2, 1)


@pytest.mark.parametrize(
    "fields",
    [
        {"rows": -1, "legitimate": -1},
        {"rows": True, "fraud": True, "reasons": {"a": 1}},
        {"rows": 2, "fraud": 1, "reasons": {"a": 2}},
        {"rows": 1, "fraud": 1, "reasons": {}},
        {"rows": 1, "fraud": 1, "reasons": {"": 1}},
        {"rows": 2, "fraud": 2, "reasons": {"a": 2, "b": 0}},
        {"rows": 1, "fraud": 1, "reasons": [("a", 1)]},
    ],
)
def test_refusals_must_add_up_by_class_and_by_reason(fields):
    with pytest.raises(ValueError, match=r"refused|reasons"):
        Refusals(**fields)


@pytest.mark.parametrize(
    ("rows", "feature_ids", "match"),
    [
        (TEST, TEST.row_ids, "validation partition only"),
        (VALIDATION, VALIDATION.row_ids[::-1], "same order"),
        (VALIDATION, VALIDATION.row_ids.astype(np.float64), "same order"),
    ],
)
def test_validation_scoring_refuses_test_rows_or_other_feature_rows_before_scoring(
    rows, feature_ids, match
):
    score = CountingScore(np.zeros(ROWS))

    with pytest.raises(ValueError, match=match):
        score_validation(
            approach="mlp",
            seed=0,
            scorer=Scorer("mlp-seed-0", "logit", score),
            features=FEATURES,
            feature_row_ids=feature_ids,
            rows=rows,
            params={},
            versions={"input": "manifest-1"},
        )
    assert score.calls == 0


def test_scoring_time_is_the_median_of_timed_calls_after_a_warm_up():
    score = CountingScore(scores_for(50))
    ticks = iter([0.0, 5.0, 10.0, 11.0, 20.0, 22.0])

    run = score_validation(
        approach="mlp",
        seed=0,
        scorer=Scorer("mlp-seed-0", "logit", score),
        features=FEATURES,
        feature_row_ids=VALIDATION.row_ids,
        rows=VALIDATION,
        params={},
        versions={"input": "manifest-1"},
        clock=lambda: next(ticks),
    )

    assert score.calls == 4
    assert run.scoring_seconds == 2.0
    assert (run.model_version, run.score_kind) == ("mlp-seed-0", "logit")
    assert run.evaluation.true_positives == 50


def test_validation_scoring_keeps_the_warm_up_scores_and_passes_the_scorer_an_array():
    # This scorer reuses one buffer and ranks the rows backwards on every timed call.
    buffer = np.zeros(ROWS)
    calls = []

    def score(features):
        assert isinstance(features, np.ndarray)
        buffer[:] = scores_for(50) if not calls else -scores_for(50)
        calls.append(features.shape)
        return buffer

    run = score_validation(
        approach="mlp",
        seed=0,
        scorer=Scorer("mlp-seed-0", "logit", score),
        features=FEATURES.tolist(),
        feature_row_ids=VALIDATION.row_ids,
        rows=VALIDATION,
        params={},
        versions={"input": "manifest-1"},
    )

    assert calls == [(ROWS, 2)] * 4
    assert (run.threshold_choice.threshold, run.evaluation.true_positives) == (10.0, 50)


@pytest.mark.parametrize(
    ("scores", "match"),
    [(np.zeros(ROWS - 1), "one score per row"), (np.full(ROWS, np.nan), "not finite")],
)
def test_validation_scoring_needs_one_finite_score_per_row(scores, match):
    with pytest.raises(ValueError, match=match):
        score_validation(
            approach="mlp",
            seed=0,
            scorer=Scorer("mlp-seed-0", "logit", CountingScore(scores)),
            features=FEATURES,
            feature_row_ids=VALIDATION.row_ids,
            rows=VALIDATION,
            params={},
            versions={"input": "manifest-1"},
        )


def test_a_rows_record_keeps_read_only_copies_and_is_equal_only_for_the_same_rows():
    ids = np.array([7, 3, 9])
    labels = [0, 1, 0]
    rows = PartitionRows(partition="validation", split="split-1", row_ids=ids, labels=labels)
    ids[0] = 99

    assert rows.row_ids.tolist() == [7, 3, 9]
    assert rows.labels.tolist() == [0, 1, 0]
    with pytest.raises(ValueError, match="read-only"):
        rows.labels[0] = 1
    same = PartitionRows(partition="validation", split="split-1", row_ids=[7, 3, 9], labels=labels)
    assert same == rows
    assert hash(same) == hash(rows)
    reordered = PartitionRows(
        partition="validation", split="split-1", row_ids=[3, 7, 9], labels=labels
    )
    assert reordered != rows
    assert reordered.labels_sha256 == rows.labels_sha256


@pytest.mark.parametrize(
    ("change", "error", "match"),
    [
        ({"row_ids": [1, 1, 2]}, ValueError, "unique"),
        ({"row_ids": [1.0, 2.0, 3.0]}, TypeError, "integers"),
        ({"row_ids": []}, ValueError, "non-empty"),
        ({"labels": [0, 2, 1]}, ValueError, "0 or 1"),
        ({"labels": [0, 0, 0]}, ValueError, "one fraud row and one legitimate row"),
        ({"labels": [1, 1, 1]}, ValueError, "one fraud row and one legitimate row"),
        ({"labels": [0, 1]}, ValueError, "one label per row ID"),
        ({"partition": "train"}, ValueError, "partition must be"),
        ({"split": ""}, ValueError, "split must be"),
    ],
)
def test_a_rows_record_refuses_rows_it_cannot_identify(change, error, match):
    fields = {
        "partition": "validation",
        "split": "split-1",
        "row_ids": [1, 2, 3],
        "labels": [0, 1, 0],
    }
    with pytest.raises(error, match=match):
        PartitionRows(**{**fields, **change})
