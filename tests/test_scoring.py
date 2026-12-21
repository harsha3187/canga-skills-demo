"""Tests for the payment scoring contract (Decision #12) and the replay that checks an endpoint."""

import dataclasses
import hashlib
import itertools
import json
import math
import os
import sys

import numpy as np
import pytest

from fraud_detection import scoring
from fraud_detection.evaluation import LARGEST_SCORE
from fraud_detection.features import FEATURE_SETS, V_MARGIN, fit_feature_transform
from fraud_detection.scoring import (
    NOT_SCORED,
    REPLAY_TOLERANCE,
    RESPONSE_FIELDS,
    PaymentRefused,
    ReferenceScores,
    ReplayCase,
    ReplayPlan,
    ReplayRefused,
    ScoreResponse,
    ScoringModel,
    compare_replay,
    evaluate_with_reference,
    handle_request,
    replay_plan,
)
from fraud_detection.selection import rank_finalists, score_validation, summarize_finalist
from fraud_detection.splitting import partitions
from fraud_detection.splitting.partitions import PartitionData, evaluate_held_out_test
from fraud_detection.synthetic import FEATURE_COLUMNS, make_transactions

TRAIN = make_transactions(600, fraud_count=60, seed=3)
TRAIN_PARTITION = PartitionData(
    role="train",
    split_id="ab" * 32,
    row_ids=np.arange(len(TRAIN)),
    features=np.array([[row[c] for c in FEATURE_COLUMNS] for row in TRAIN], dtype=np.float64),
    labels=np.array([row["Class"] for row in TRAIN], dtype=np.uint8),
    _issued_by=partitions._ISSUE,
)
TRANSFORM = fit_feature_transform("log_amount", TRAIN_PARTITION)
DELETE = object()
MARK = 123.456


def v_sum(features):
    return np.asarray(features)[:, :28].sum(axis=1)


def make_model(score=v_sum, threshold=1.0, transform=TRANSFORM):
    return ScoringModel("mlp-seed-1", "logit", threshold, transform, score)


def payment(index=0, transaction_id="txn-000123", **changes):
    fields = {"transaction_id": transaction_id, **{c: TRAIN[index][c] for c in FEATURE_COLUMNS}}
    fields.update(changes)
    return {key: value for key, value in fields.items() if value is not DELETE}


def body(index=0, **changes):
    return json.dumps(payment(index, **changes))


def answer(model, request):
    status, text = handle_request(model, request)
    return status, json.loads(text)


# The contract.


@pytest.mark.parametrize(
    "transaction_id", ["txn-000123", "order/123", "two\nlines", "é \x00 \ud800"]
)
def test_a_valid_payment_gets_back_its_own_id_the_version_its_score_and_its_flag(transaction_id):
    model = make_model()
    raw = [[TRAIN[0][c] for c in FEATURE_COLUMNS]]
    expected = float(model.score_raw(raw)[0])

    status, text = handle_request(model, body(transaction_id=transaction_id))

    assert status == 200
    assert text.isascii()
    data = json.loads(text)
    assert tuple(data) == RESPONSE_FIELDS
    assert data == {
        "transaction_id": transaction_id,
        "model_version": "mlp-seed-1",
        "score": expected,
        "review_flag": expected >= 1.0,
    }


def test_bytes_whole_numbers_and_minus_zero_are_read_as_the_same_payment():
    model = make_model()
    text = body(Time=406.0, Amount=0.0)
    expected = answer(model, text)

    for variant in (
        text.encode("utf-8"),
        text.replace('"Time": 406.0', '"Time": 406'),
        text.replace('"Amount": 0.0', '"Amount": -0'),
        text.replace('"Amount": 0.0', '"Amount": -0.0'),
    ):
        assert answer(model, variant) == expected
    assert answer(model, body(Time=-0.0))[0] == 200


def test_a_payment_holding_class_is_refused():
    assert answer(make_model(), body(Class=0)) == (400, {"error": "Class is not accepted"})


def replace_mark(text):
    return lambda request: request.replace(str(MARK), text)


@pytest.mark.parametrize(
    ("request_body", "message"),
    [
        (body(V7=DELETE), "missing field: V7"),
        (body(V7=DELETE, Amount=DELETE), "missing fields: V7, Amount"),
        (body(secret_field_987=MARK), "1 unknown field is not accepted"),
        (body(a_987=1.0, b_987=2.0), "2 unknown fields are not accepted"),
        (body(V3="secret-987"), "V3 must be a number"),
        (body(V3=True), "V3 must be a number"),
        (body(V3=[987.5]), "V3 must be a number"),
        (body(V3=math.nan), "V3 must be a finite number"),
        (body(V3=-math.inf), "V3 must be a finite number"),
        (replace_mark("98765e400")(body(V3=MARK)), "V3 must be a finite number"),
        (replace_mark("9876" * 100)(body(V3=MARK)), "V3 must be a finite number"),
        (body(Amount=-9.87), "Amount must be 0 or more"),
        (replace_mark("-9876e-400")(body(Time=MARK)), "Time must be 0 or more"),
        (replace_mark("-98760")(body(Amount=MARK)), "Amount must be 0 or more"),
        (body()[:-1] + ', "V3": 987.5}', "the body repeats a key"),
        (body(transaction_id=""), "transaction_id must be a nonempty string"),
        (body(transaction_id=98765), "transaction_id must be a nonempty string"),
        (body(transaction_id=None), "transaction_id must be a nonempty string"),
        (body(transaction_id="x" * 16_384), "the body is larger than 16384 bytes"),
        (body(transaction_id="é" * 8_100), "the body is larger than 16384 bytes"),
        (body(transaction_id="987").encode() + b"\xff", "the body is not UTF-8"),
        (body(transaction_id="987\ud800").replace("\\ud800", "\ud800"), "the body is not UTF-8"),
        ("[" * 8_000 + "]" * 8_000, "the body must be a JSON object"),
        (json.dumps([payment()]), "the body must be a JSON object"),
        (body(transaction_id="secret-987")[:-1], "the body is not valid JSON"),
        (None, "the body must be text"),
    ],
)
def test_a_payment_outside_the_contract_is_refused_without_quoting_it(request_body, message):
    status, text = handle_request(make_model(), request_body)

    assert (status, json.loads(text)) == (400, {"error": message})
    for secret in ("987", "123.456", "secret"):
        assert secret not in text


def standardized_out(column, deviations):
    index = TRANSFORM.features.index(column)
    return TRANSFORM.mean[index] + deviations * TRANSFORM.scale[index]


class Recorded:
    """A score function that records the rows it is given."""

    def __init__(self, score=v_sum):
        self.score = score
        self.calls = []

    def __call__(self, features):
        self.calls.append(np.array(features))
        return self.score(features)


def unit_v5():
    """TRANSFORM with V5's train mean 0 and scale 1, so a raw V5 is its standardized value.

    V5's train range is so wide that only the 1000-deviation backstop can refuse a V5 (D-45).
    """
    index = TRANSFORM.features.index("V5")
    mean, scale, distance = (
        list(TRANSFORM.mean),
        list(TRANSFORM.scale),
        list(TRANSFORM.max_v_distance),
    )
    mean[index], scale[index], distance[index] = 0.0, 1.0, 1e300
    return dataclasses.replace(
        TRANSFORM, mean=tuple(mean), scale=tuple(scale), max_v_distance=tuple(distance)
    )


def outside(column):
    """The reason a payment with column outside the train range is refused (D-123)."""
    if column == "Amount":
        return "Amount is more than 2 times the largest train Amount"
    return f"{column} is more than 5 times its largest train distance from the train mean"


def beyond_1000(feature):
    return f"{feature} is more than 1000 train standard deviations from the train mean"


JUST_OVER_1000 = math.nextafter(1000.0, math.inf)


@pytest.mark.parametrize("value", [1000.0, -1000.0])
def test_a_feature_exactly_1000_train_deviations_out_is_scored(value):
    score = Recorded()

    assert answer(make_model(score, transform=unit_v5()), body(V5=value))[0] == 200
    assert len(score.calls) == 1


@pytest.mark.parametrize("value", [JUST_OVER_1000, -JUST_OVER_1000, 1001.0, -1001.0])
def test_a_feature_more_than_1000_train_deviations_out_is_refused_naming_it(value):
    score = Recorded()

    status, text = handle_request(make_model(score, transform=unit_v5()), body(V5=value))

    assert (status, json.loads(text)) == (400, {"error": beyond_1000("V5")})
    assert score.calls == []


def test_a_feature_too_large_for_float32_once_standardized_is_refused():
    assert answer(make_model(transform=unit_v5()), body(V5=1e300)) == (
        400,
        {"error": "a standardized feature is too large for float32"},
    )


@pytest.mark.parametrize("feature_set", FEATURE_SETS)
def test_an_amount_far_past_the_train_range_is_refused_under_every_feature_set(feature_set):
    score = Recorded()
    model = make_model(score, transform=fit_feature_transform(feature_set, TRAIN_PARTITION))

    assert answer(model, body(Amount=1e300)) == (400, {"error": outside("Amount")})
    assert score.calls == []
    assert answer(model, body())[0] == 200
    assert len(score.calls) == 1


def test_an_amount_of_twice_the_largest_train_amount_is_scored_and_the_next_float_is_not():
    largest = 2 * TRANSFORM.max_amount

    assert answer(make_model(), body(Amount=largest))[0] == 200
    assert answer(make_model(), body(Amount=math.nextafter(largest, math.inf))) == (
        400,
        {"error": outside("Amount")},
    )


@pytest.mark.parametrize("column", ["V1", "V28"])
@pytest.mark.parametrize("side", [-1.0, 1.0], ids=["below", "above"])
def test_a_v_at_the_edge_of_its_train_range_is_scored_and_the_next_float_out_is_not(column, side):
    index = int(column[1:]) - 1
    edge = TRANSFORM.mean[index] + side * (V_MARGIN * TRANSFORM.max_v_distance[index])

    assert answer(make_model(), body(**{column: edge}))[0] == 200
    assert answer(make_model(), body(**{column: math.nextafter(edge, side * math.inf)})) == (
        400,
        {"error": outside(column)},
    )


@pytest.mark.parametrize("column", [f"V{i}" for i in range(1, 29)])
def test_a_v_800_train_deviations_below_its_mean_is_refused_naming_it(column):
    score = Recorded()

    status, data = answer(make_model(score), body(**{column: standardized_out(column, -800.0)}))

    assert (status, data) == (400, {"error": outside(column)})
    assert score.calls == []


def test_the_train_range_is_checked_before_the_1000_deviation_backstop_amount_first():
    model = make_model()

    assert answer(model, body(V5=standardized_out("V5", 1001.0))) == (
        400,
        {"error": outside("V5")},
    )
    assert answer(model, body(V1=standardized_out("V1", -800.0), Amount=1e300)) == (
        400,
        {"error": outside("Amount")},
    )


def test_time_has_no_train_range():
    model = make_model(transform=fit_feature_transform("log_amount_daily_cycle", TRAIN_PARTITION))

    assert answer(model, body(Time=1e300))[0] == 200


def recorded_mlp():
    from fraud_detection.models import build_model
    from fraud_detection.training import predict_logits

    network = build_model("mlp", TRANSFORM.n_features, dropout=0.0, seed=7)
    return Recorded(lambda features: predict_logits(network, features))


@pytest.mark.parametrize(
    "signs",
    [[1] * 28, [-1] * 28, [1, -1] * 14, [1] * 14 + [-1] * 14],
    ids=["all plus", "all minus", "alternating", "half and half"],
)
def test_the_payments_from_issue_41_are_refused_before_the_network_sees_them(signs):
    score = recorded_mlp()
    model = make_model(score)
    extreme = {f"V{i}": sign * 3.4e38 for i, sign in enumerate(signs, start=1)}

    assert answer(model, body(**extreme)) == (400, {"error": outside("V1")})
    assert score.calls == []
    assert answer(model, body())[0] == 200
    assert len(score.calls) == 1


@pytest.mark.parametrize(
    "signs", [[-1] * 28, [1, -1] * 14], ids=["all at -800", "alternating at 800"]
)
def test_the_payments_from_issue_109_are_refused_before_the_network_sees_them(signs):
    score = recorded_mlp()
    extreme = {
        f"V{i}": standardized_out(f"V{i}", sign * 800.0) for i, sign in enumerate(signs, start=1)
    }

    assert answer(make_model(score), body(**extreme)) == (400, {"error": outside("V1")})
    assert score.calls == []


def test_a_batch_scores_each_refused_row_as_the_largest_score_unseen_by_the_model():
    score = Recorded()
    model = make_model(score, transform=unit_v5())
    raw = np.array([[TRAIN[i][c] for c in FEATURE_COLUMNS] for i in range(5)])
    raw[1, FEATURE_COLUMNS.index("V5")] = 2000.0
    raw[2, FEATURE_COLUMNS.index("V9")] = standardized_out("V9", -800.0)
    raw[4, FEATURE_COLUMNS.index("Amount")] = 1e300

    scores = model.score_raw(raw)

    reasons = (None, beyond_1000("V5"), outside("V9"), None, outside("Amount"))
    assert len(score.calls) == 1
    assert np.array_equal(score.calls[0], model.transform.apply(raw[[0, 3]]))
    assert scores[[1, 2, 4]].tolist() == [LARGEST_SCORE] * 3
    assert model.refused_rows(raw) == reasons
    for row, reason, batch_score in zip(raw.tolist(), reasons, scores.tolist(), strict=True):
        fields = dict(zip(FEATURE_COLUMNS, row, strict=True))
        status, data = answer(model, json.dumps({"transaction_id": "t", **fields}))
        if reason is None:
            assert (status, data["score"]) == (200, batch_score)
        else:
            assert (status, data) == (400, {"error": reason})


def test_a_batch_with_every_row_refused_never_calls_the_model():
    score = Recorded()
    raw = np.array([[TRAIN[i][c] for c in FEATURE_COLUMNS] for i in range(3)])
    raw[:, FEATURE_COLUMNS.index("Amount")] = 1e300

    assert make_model(score).score_raw(raw).tolist() == [LARGEST_SCORE] * 3
    assert score.calls == []


def test_a_score_at_the_threshold_is_flagged_and_one_just_below_it_is_not():
    threshold = 2.5
    below = float(np.nextafter(threshold, -np.inf))

    def constant(value):
        return lambda features: np.full(len(features), value)

    assert answer(make_model(constant(threshold), threshold), body())[1]["review_flag"] is True
    assert answer(make_model(constant(below), threshold), body())[1]["review_flag"] is False


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_a_score_that_is_not_a_finite_number_is_flagged_as_the_largest_score(value):
    model = make_model(lambda features: np.full(len(features), value))

    status, data = answer(model, body())

    assert status == 200
    assert (data["score"], data["review_flag"]) == (LARGEST_SCORE, True)


# A sigmoid of both sides ties each False case with a flag; halving both ties the last one.
@pytest.mark.parametrize(
    ("score", "threshold", "flagged"),
    [
        (LARGEST_SCORE, -LARGEST_SCORE, True),
        (LARGEST_SCORE, 0.0, True),
        (LARGEST_SCORE, LARGEST_SCORE, True),
        (float(np.nextafter(LARGEST_SCORE, 0)), LARGEST_SCORE, False),
        (sys.float_info.min, math.nextafter(sys.float_info.min, math.inf), False),
    ],
)
def test_the_flag_compares_the_raw_score_with_the_threshold(score, threshold, flagged):
    model = make_model(lambda features: np.full(len(features), score), threshold)

    status, data = answer(model, body())

    assert status == 200
    assert (data["score"], data["review_flag"]) == (score, flagged)


def fail(features):
    raise RuntimeError("secret 987")


def refuse(features):
    raise PaymentRefused("secret 987")


@pytest.mark.parametrize(
    "score",
    [fail, refuse, lambda features: np.zeros((len(features), 2)), lambda features: "secret 987"],
)
def test_a_model_that_fails_answers_500_without_its_error(score, caplog):
    status, text = handle_request(make_model(score), body())

    assert (status, json.loads(text)) == (500, {"error": NOT_SCORED})
    assert "987" not in caplog.text
    assert "was not scored" in caplog.text


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"threshold": True}, TypeError),
        ({"threshold": math.nan}, ValueError),
        ({"threshold": 10**400}, ValueError),
        ({"transform": object()}, TypeError),
        ({"score": None}, TypeError),
    ],
)
def test_a_scoring_model_needs_a_finite_threshold_a_transform_and_a_score(change, error):
    with pytest.raises(error):
        make_model(**change)


def test_an_mlp_scores_a_payment_alone_as_it_does_in_a_batch():
    from fraud_detection.models import build_model
    from fraud_detection.training import predict_logits

    network = build_model("mlp", TRANSFORM.n_features, dropout=0.0, seed=7)
    model = make_model(lambda features: predict_logits(network, features))
    rows = range(0, 600, 12)
    batch = model.score_raw([[TRAIN[i][c] for c in FEATURE_COLUMNS] for i in rows])

    alone = [model.score_payment(body(i)).score for i in rows]

    assert np.abs(np.array(alone) - batch).max() <= REPLAY_TOLERANCE


# The reference scores and the replay plan, on the synthetic frozen split.


class Setup:
    """A ranking scored on the frozen split's validation rows, and its winner as a ScoringModel."""

    def __init__(self, frozen):
        self.frozen = frozen
        training = frozen.training()
        self.transform = fit_feature_transform("log_amount", training.train)
        validation = training.validation
        rows = validation.rows_record()
        ticks = itertools.count(0.0, 1.0)
        runs = [
            score_validation(
                approach="mlp",
                seed=seed,
                scorer=self.model(f"mlp-seed-{seed}", 0.0).scorer(),
                features=validation.features,
                feature_row_ids=rows.row_ids,
                rows=rows,
                params={"hidden_units": 64},
                versions={"input": validation.split_id},
                clock=lambda: next(ticks),
            )
            for seed in (0, 1, 2)
        ]
        self.ranking = rank_finalists([summarize_finalist(runs)])
        run = self.ranking.winner.median_run
        self.version, self.threshold = run.model_version, run.threshold_choice.threshold

    def model(self, version=None, threshold=None, score=v_sum, transform=None):
        return ScoringModel(
            version or self.version,
            "logit",
            self.threshold if threshold is None else threshold,
            transform or self.transform,
            score,
        )

    def reference(self, model=None):
        return evaluate_with_reference(
            self.frozen.manifest(),
            self.frozen.folders["test"],
            ranking=self.ranking,
            model=model or self.model(),
        )


@pytest.fixture
def setup(frozen):
    return Setup(frozen)


def test_the_reference_scores_are_the_ones_the_held_out_evaluation_used(setup):
    reference = setup.reference()
    direct = evaluate_held_out_test(
        setup.frozen.manifest(),
        setup.frozen.folders["test"],
        ranking=setup.ranking,
        scorer=setup.model().scorer(),
    )

    test = reference.evaluation.test
    assert reference.evaluation.result.evaluation == direct.result.evaluation
    assert np.array_equal(reference.scores, setup.model().score_raw(test.features))
    assert not reference.refused.any()
    assert not reference.scores.flags.writeable
    assert not reference.refused.flags.writeable
    with pytest.raises(ValueError, match="WRITEABLE"):
        reference.scores.setflags(write=True)
    with pytest.raises(ValueError, match="issued only by evaluate_with_reference"):
        ReferenceScores(reference.evaluation, reference.model, reference.scores, reference.refused)


def narrowed(setup, refused):
    """The setup's model, its train Amount range narrowed so it refuses that many test rows."""
    test = partitions._read_partition(setup.frozen.manifest(), "test", setup.frozen.folders["test"])
    amounts = np.sort(test.features[:, FEATURE_COLUMNS.index("Amount")])
    transform = dataclasses.replace(setup.transform, max_amount=amounts[-refused - 1] / 2)
    return setup.model(transform=transform)


def test_test_rows_outside_the_train_range_are_counted_flagged_and_never_replayed(setup):
    model = narrowed(setup, 50)

    reference = setup.reference(model)

    test, result = reference.evaluation.test, reference.evaluation.result
    amounts = test.features[:, FEATURE_COLUMNS.index("Amount")]
    assert np.array_equal(reference.refused, amounts > 2 * model.transform.max_amount)
    assert reference.refused.sum() == 50
    assert np.all(reference.scores[reference.refused] == LARGEST_SCORE)
    fraud = int(test.labels[reference.refused].sum())
    assert (result.refusals.rows, result.refusals.fraud, result.refusals.legitimate) == (
        50,
        fraud,
        50 - fraud,
    )
    assert dict(result.refusals.reasons) == {outside("Amount"): 50}
    plan = replay_plan(reference)
    refused_ids = set(test.row_ids[reference.refused].tolist())
    assert not refused_ids & {case.row_id for case in plan.cases}
    assert compare_replay(plan, [handle_request(model, case.body) for case in plan.cases]).passed


def test_a_replay_is_refused_when_the_model_scored_too_few_test_rows(setup):
    reference = setup.reference(narrowed(setup, 301))

    with pytest.raises(ReplayRefused, match="the model scored 99 test rows, fewer than 100"):
        replay_plan(reference)


def test_a_model_without_the_frozen_threshold_or_split_is_refused_before_test_is_read(setup):
    os.remove(setup.frozen.path("test"))

    with pytest.raises(ReplayRefused, match="not the winner's frozen threshold"):
        setup.reference(setup.model(threshold=float(np.nextafter(setup.threshold, np.inf))))
    with pytest.raises(ReplayRefused, match="not fitted on this split"):
        setup.reference(setup.model(transform=TRANSFORM))


def nearest(scores, threshold, side, count):
    distance = np.abs(scores - threshold)
    rows = np.flatnonzero(side & (distance > REPLAY_TOLERANCE))
    return set(rows[np.argsort(distance[rows], kind="stable")][:count].tolist())


def test_the_plan_holds_100_cases_both_classes_and_the_20_nearest_the_threshold(setup):
    reference = setup.reference()
    test, scores, threshold = reference.evaluation.test, reference.scores, setup.threshold

    plan = replay_plan(reference)

    cases = plan.cases
    positions = np.searchsorted(test.row_ids, [case.row_id for case in cases])
    near = [p for p, case in zip(positions, cases, strict=True) if case.near_threshold]
    fill = [p for p, case in zip(positions, cases, strict=True) if not case.near_threshold]
    assert [case.transaction_id for case in cases] == [f"replay-{n:03d}" for n in range(100)]
    assert [case.row_id for case in cases] == sorted(case.row_id for case in cases)
    assert set(near) == nearest(scores, threshold, scores < threshold, 10) | nearest(
        scores, threshold, scores >= threshold, 10
    )
    assert plan.fraud_cases == int(test.labels[positions].sum())
    assert int(test.labels[fill].sum()) == 40
    assert all(abs(case.expected.score - threshold) > REPLAY_TOLERANCE for case in cases)
    assert all(case.expected.score == scores[p] for p, case in zip(positions, cases, strict=True))
    assert not any("Class" in case.body for case in cases)
    assert replay_plan(reference) == plan


def test_with_a_threshold_above_every_test_score_the_near_cases_are_all_below_it(setup):
    reference = setup.reference(setup.model(score=lambda features: v_sum(features) - 1e6))

    plan = replay_plan(reference)

    near = [case for case in plan.cases if case.near_threshold]
    assert len(near) == 20
    assert not any(case.expected.review_flag for case in plan.cases)
    assert 0 < plan.fraud_cases < 100


def test_the_endpoint_passes_the_replay_and_a_model_shifted_by_001_fails_it(setup):
    plan = replay_plan(setup.reference())

    same = compare_replay(plan, [handle_request(setup.model(), c.body) for c in plan.cases])
    shifted_model = setup.model(score=lambda features: v_sum(features) + 0.01)
    shifted = compare_replay(plan, [handle_request(shifted_model, c.body) for c in plan.cases])

    assert (same.passed, same.cases, same.mismatches, same.max_score_difference) == (
        True,
        100,
        (),
        0.0,
    )
    assert not shifted.passed
    assert "case 0 (replay-000): score differs by more than 0.00001" in shifted.mismatches


def pick(scores, labels, *, threshold=0.0, row_ids=None, size, near):
    row_ids = np.arange(len(scores)) if row_ids is None else np.array(row_ids)
    return scoring._pick(
        row_ids, np.array(labels), np.array(scores), threshold, "ab" * 32, size=size, near=near
    )


def test_the_only_fraud_row_is_picked_even_inside_the_band():
    scores = [-5.0, -4.0, -3.0, 3.0, 4.0, 5.0, 2e-6]
    labels = [0, 0, 0, 0, 0, 0, 1]

    picked = pick(scores, labels, size=4, near=2)

    assert (6, False) in picked
    assert [near for _, near in picked].count(True) == 2


def test_rows_inside_the_band_make_up_the_size_farthest_first_ties_to_the_smaller_row_id():
    scores = [-5.0, 5.0, 1e-6, -1e-6, 5e-7, 0.0]
    labels = [0, 1, 0, 0, 0, 0]

    picked = pick(scores, labels, row_ids=[10, 11, 15, 12, 13, 14], size=3, near=0)

    assert picked == [(0, False), (1, False), (3, False)]


def small_plan(threshold=1.0, scores=(0.0, 2.0)):
    cases = tuple(
        ReplayCase(
            transaction_id=f"replay-{n:03d}",
            row_id=(n + 1) * 10,
            near_threshold=False,
            body=body(n, transaction_id=f"replay-{n:03d}"),
            expected=ScoreResponse(f"replay-{n:03d}", "mlp-seed-1", score, score >= threshold),
        )
        for n, score in enumerate(scores)
    )
    return ReplayPlan("cd" * 32, "mlp-seed-1", threshold, 1, cases)


def test_a_saved_plan_reads_back_equal_even_with_a_row_id_past_float_precision():
    plan = small_plan()
    big = dataclasses.replace(
        plan, cases=(plan.cases[0], dataclasses.replace(plan.cases[1], row_id=2**53 + 1))
    )

    for each in (plan, big):
        assert ReplayPlan.from_json(each.to_json(), expected_id=each.plan_id) == each
    assert ReplayPlan.from_json(big.to_json(), expected_id=big.plan_id).cases[1].row_id == 2**53 + 1


def resigned(edit, plan):
    data = json.loads(plan.to_json())
    edit(data)
    data.pop("plan_id")
    text = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    data["plan_id"] = hashlib.sha256(text.encode("ascii")).hexdigest()
    return json.dumps(data), data["plan_id"]


def add_class(data):
    case = data["cases"][0]
    case["body"] = case["body"][:-1] + ', "Class": 1}'


def test_a_changed_foreign_or_invalid_plan_is_refused():
    plan = small_plan()
    text = plan.to_json()
    with_class, class_id = resigned(add_class, plan)
    with_int_score, int_id = resigned(lambda d: d["cases"][0]["expected"].update(score=0), plan)

    refusals = [
        (text.replace('"score": 2.0', '"score": 2.5'), plan.plan_id, "does not match its plan_id"),
        (text, "ef" * 32, "not the expected plan"),
        (text.replace("{", '{"extra": 1, ', 1), plan.plan_id, "needs exactly the fields"),
        (with_class, class_id, "the plan's contents are not valid"),
        (with_int_score, int_id, "the threshold and scores must be floats"),
        (text, plan.plan_id.upper(), "expected_id must be 64 lowercase"),
        ("[" * 1_000_000 + "]" * 1_000_000, plan.plan_id, "replay_plan.json is nested too deeply"),
    ]
    for saved, expected_id, message in refusals:
        with pytest.raises(ReplayRefused, match=message):
            ReplayPlan.from_json(saved, expected_id=expected_id)


def answers(plan, **changes):
    return [
        (200, json.dumps({**dataclasses.asdict(case.expected), **changes})) for case in plan.cases
    ]


def first_mismatch(plan, received):
    report = compare_replay(plan, received)
    assert not report.passed
    return report.mismatches[0]


def test_a_score_off_by_exactly_the_tolerance_passes_and_one_just_past_it_fails():
    plan = small_plan()
    received = answers(plan)

    received[0] = (200, ScoreResponse("replay-000", "mlp-seed-1", 1e-5, False).to_json())
    assert compare_replay(plan, received).passed
    just_past = float(np.nextafter(1e-5, 1.0))
    received[0] = (200, ScoreResponse("replay-000", "mlp-seed-1", just_past, False).to_json())
    assert first_mismatch(plan, received) == (
        "case 0 (replay-000): score differs by more than 0.00001"
    )


@pytest.mark.parametrize(
    ("threshold", "recorded", "flag", "same_side", "other_side"),
    [
        (0.0, 0.0, True, 0.000005, -0.000005),
        (0.0, -0.000005, False, -0.000001, 0.0),
        (1.0, 1.0, True, 1.000005, 0.999995),
    ],
)
def test_a_flag_that_disagrees_with_its_own_score_fails_even_within_the_tolerance(
    threshold, recorded, flag, same_side, other_side
):
    plan = small_plan(threshold=threshold, scores=(recorded, 2.0))
    received = answers(plan)

    received[0] = (200, ScoreResponse("replay-000", "mlp-seed-1", same_side, flag).to_json())
    assert compare_replay(plan, received).passed
    received[0] = (200, ScoreResponse("replay-000", "mlp-seed-1", other_side, flag).to_json())
    report = compare_replay(plan, received)

    assert (report.passed, report.mismatches) == (
        False,
        ("case 0 (replay-000): review_flag does not match the score",),
    )


@pytest.mark.parametrize(
    ("threshold", "recorded", "score", "flag", "problems"),
    [
        (0.0, 0.0, -0.000005, False, ("review_flag differs",)),
        (1.0, 0.0, 0.0, True, ("review_flag differs", "review_flag does not match the score")),
    ],
)
def test_an_answer_with_a_changed_flag_gets_exactly_its_flag_mismatches_in_order(
    threshold, recorded, score, flag, problems
):
    plan = small_plan(threshold=threshold, scores=(recorded, 2.0))
    received = answers(plan)
    received[0] = (200, ScoreResponse("replay-000", "mlp-seed-1", score, flag).to_json())

    report = compare_replay(plan, received)

    assert (report.passed, report.mismatches) == (
        False,
        tuple(f"case 0 (replay-000): {problem}" for problem in problems),
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"transaction_id": "replay-987"}, "transaction_id differs"),
        ({"model_version": "mlp-seed-987"}, "model_version differs"),
        ({"review_flag": True}, "review_flag differs"),
        ({"secret_987": 1}, "the answer must hold exactly"),
        ({"score": "secret-987"}, "the answer's fields have the wrong types"),
        ({"review_flag": 1}, "the answer's fields have the wrong types"),
        ({"score": math.nan}, "the answer's fields have the wrong types"),
    ],
)
def test_an_answer_that_differs_is_named_by_case_and_field_without_quoting_it(change, message):
    received = answers(small_plan())
    received[0] = answers(small_plan(), **change)[0]

    mismatch = first_mismatch(small_plan(), received)

    assert mismatch.startswith(f"case 0 (replay-000): {message}")
    assert "987" not in mismatch


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        ((500, '{"error": "the payment was not scored"}'), "the status is not 200"),
        ((True, "{}"), "the status is not 200"),
        ((200, "secret 987"), "the answer is not valid JSON"),
        ((200, "[" * 20_000 + "]" * 20_000), "the answer is nested too deeply"),
        ((200, "x" * 65_537), "the answer is larger than 65536 bytes"),
        ((200, None), "the answer must be text"),
        (
            (200, '{"transaction_id": "replay-000"}'),
            "the answer must hold exactly transaction_id, model_version, score, review_flag",
        ),
        ("secret 987", "the answer is not a (status, text) pair"),
    ],
)
def test_an_answer_that_is_not_a_scored_payment_fails_without_quoting_it(answer, message):
    received = answers(small_plan())
    received[0] = answer

    report = compare_replay(small_plan(), received)

    assert report.mismatches == (f"case 0 (replay-000): {message}",)
    assert report.max_score_difference == math.inf


def test_a_replay_with_the_wrong_number_of_answers_fails():
    plan = small_plan()

    report = compare_replay(plan, answers(plan)[:1])

    assert (report.passed, report.mismatches) == (False, ("expected 2 answers, got 1",))
