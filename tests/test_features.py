"""Tests for the three feature sets and their saved standardization, on synthetic rows only."""

import dataclasses
import hashlib
import json
import math

import numpy as np
import pytest

from fraud_detection import features
from fraud_detection.features import (
    FEATURE_SETS,
    MAX_TRANSFORM_BYTES,
    TRANSFORM_NAME,
    FeatureTransform,
    TransformRefused,
    feature_names,
    fit_feature_transform,
    load_transform,
    raw_features,
    save_transform,
)
from fraud_detection.splitting import partitions
from fraud_detection.splitting.partitions import PartitionData
from fraud_detection.synthetic import FEATURE_COLUMNS, make_transactions

SPLIT_ID = "ab" * 32
V_NAMES = tuple(f"V{i}" for i in range(1, 29))
TRAIN = make_transactions(600, fraud_count=60, seed=3)
DELETE = object()


def partition(rows=TRAIN, role="train", **changes):
    """Rows the split reader could not give, so the test borrows its private token."""
    values = [[row[column] for column in FEATURE_COLUMNS] for row in rows]
    fields = {
        "role": role,
        "split_id": SPLIT_ID,
        "row_ids": np.arange(len(rows)),
        "features": np.array(values, dtype=np.float64).reshape(len(rows), len(FEATURE_COLUMNS)),
        "labels": np.array([row["Class"] for row in rows], dtype=np.uint8),
    }
    return PartitionData(**{**fields, **changes}, _issued_by=partitions._ISSUE)


def payload(**changes):
    return {**dict.fromkeys(FEATURE_COLUMNS, 1.0), **changes}


def row(**changes):
    return [payload(**changes)[column] for column in FEATURE_COLUMNS]


def identity(feature_set):
    """A transform that leaves the engineered columns as they are, to check them directly."""
    count = len(feature_names(feature_set))
    return FeatureTransform(
        feature_set, SPLIT_ID, 2, (0.0,) * count, (1.0,) * count, 1.0, (1.0,) * 28
    )


def digest(body):
    """The transform ID of a saved body, worked out here rather than by the code under test."""
    rest = {key: value for key, value in body.items() if key != "transform_id"}
    text = json.dumps(rest, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


# The feature sets.


def test_every_feature_set_is_v1_to_v28_and_its_own_columns_never_class_ids_or_raw_time():
    assert FEATURE_SETS == ("raw_amount", "log_amount", "log_amount_daily_cycle")
    assert feature_names("raw_amount") == (*V_NAMES, "Amount")
    assert feature_names("log_amount") == (*V_NAMES, "log1p_Amount")
    assert feature_names("log_amount_daily_cycle") == (
        *V_NAMES,
        "log1p_Amount",
        "Time_day_sin",
        "Time_day_cos",
    )
    for name in ("Time", "Class", "", None):
        with pytest.raises(ValueError, match="feature_set must be one of"):
            feature_names(name)


def test_each_column_comes_from_the_raw_value_it_names():
    # Time 21600 is a quarter of a day, and log1p(e - 1) is 1.
    raw = [[21600.0, *range(1, 29), math.e - 1]]

    assert identity("raw_amount").apply(raw).tolist() == [[*range(1, 29), math.e - 1]]
    logged = identity("log_amount").apply(raw)
    assert logged[0].tolist() == pytest.approx([*range(1, 29), 1.0], abs=1e-12)
    cycle = identity("log_amount_daily_cycle").apply(raw)
    assert cycle.shape == (1, 31)
    assert cycle[0].tolist() == pytest.approx([*range(1, 29), 1.0, 1.0, 0.0], abs=1e-12)


def test_a_payload_gives_the_same_row_whatever_the_order_of_its_fields():
    values = {column: TRAIN[0][column] for column in FEATURE_COLUMNS}
    backwards = dict(reversed(values.items()))

    assert raw_features([values]).tolist() == [list(values.values())]
    assert raw_features([backwards]).tolist() == [list(values.values())]
    assert raw_features([]).shape == (0, len(FEATURE_COLUMNS))


@pytest.mark.parametrize(
    "bad",
    [
        {column: 1.0 for column in FEATURE_COLUMNS if column != "V7"},
        payload(Class=1),
        payload(transaction_id="tx-secret-77"),
        payload(V3=True),
        payload(Amount="12.5"),
        payload(Amount=10**400),
        [1.0] * len(FEATURE_COLUMNS),
    ],
    ids=["a missing field", "Class", "an ID", "a bool", "text", "a huge int", "not a mapping"],
)
def test_a_payload_needs_exactly_the_raw_fields_and_its_error_names_none_of_its_content(bad):
    with pytest.raises(ValueError, match=r"^payload 1: ") as refused:
        raw_features([payload(), bad])

    for content in ("V3", "V7", "Class", "transaction_id", "tx-secret-77", "12.5", "Amount"):
        assert content not in str(refused.value)


def test_a_zero_amount_is_valid_and_a_negative_or_non_finite_value_is_refused():
    for feature_set in FEATURE_SETS:
        assert identity(feature_set).apply_payloads([payload(Amount=0.0)])[0, 28] == 0.0
        # Amount 0 and log1p(0) are both 0, so a fitted transform puts it at -mean / scale.
        fitted = fit_feature_transform(feature_set, partition())
        zero = fitted.apply_payloads([payload(Amount=0.0)])[0, 28]
        assert zero == -fitted.mean[28] / fitted.scale[28]
    for change, message in [
        ({"Amount": -0.01}, "raw column Amount: must be 0 or more"),
        ({"Time": -1.0}, "raw column Time: must be 0 or more"),
        ({"V5": math.nan}, "raw column V5: not a finite number"),
        ({"Amount": math.inf}, "raw column Amount: not a finite number"),
    ]:
        with pytest.raises(ValueError, match=message):
            identity("log_amount").apply_payloads([payload(**change)])


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ([row()[:-1]], r"must have shape \(rows, 30\)"),
        (row(), r"must have shape \(rows, 30\)"),
        ([row(), row()[:-1]], "must be a table of numbers"),
        ([[True] * 30], "must be integers or floats"),
        ([row(V3=True)], "must be integers or floats"),
        ([[10**400] * 30], "must be integers or floats"),
        ([["1.0"] * 30], "must be integers or floats"),
        (np.ma.masked_array([row()], mask=[[False] * 29 + [True]]), "must not be a masked array"),
    ],
    ids=[
        "29 columns",
        "one flat row",
        "ragged rows",
        "bools",
        "a bool among floats",
        "a huge int",
        "text",
        "a masked array",
    ],
)
def test_apply_takes_only_a_table_of_the_30_raw_numbers(raw, message):
    with pytest.raises(ValueError, match=message):
        identity("raw_amount").apply(raw)


def test_the_daily_cycle_starts_again_every_86400_seconds():
    cycle = identity("log_amount_daily_cycle")

    def sin_cos(*times):
        return cycle.apply_payloads([payload(Time=time) for time in times])[:, 29:]

    assert sin_cos(0.0, 86400.0, 172800.0).tolist() == [[0.0, 1.0]] * 3
    assert sin_cos(86399.0)[0].tolist() == pytest.approx([0.0, 1.0], abs=1e-4)
    assert sin_cos(43200.0)[0].tolist() == pytest.approx([0.0, -1.0], abs=1e-12)
    # A fraction of a second is kept, on the first day and the next.
    expected = math.sin(2 * math.pi * 0.1 / 86400)
    assert sin_cos(0.1, 86400.1)[:, 0].tolist() == pytest.approx([expected] * 2, rel=1e-6)

    raw = partition().features
    later = raw.copy()
    later[:, 0] += 3 * 86400
    for feature_set in FEATURE_SETS:
        assert (
            identity(feature_set).apply(later).tolist() == identity(feature_set).apply(raw).tolist()
        )


def test_a_standardized_feature_too_large_for_float32_is_refused():
    transform = identity("raw_amount")
    largest = float(np.finfo(np.float32).max)

    with pytest.raises(ValueError, match="too large for float32"):
        transform.apply([row(Amount=1e300)])
    with pytest.raises(ValueError, match="too large for float32"):
        transform.apply_payloads([payload(Amount=1e300)])
    assert transform.apply([row(Amount=largest)])[0, 28] == largest


@pytest.mark.skipif(
    np.finfo(np.longdouble).max <= np.finfo(np.float64).max, reason="longdouble is float64 here"
)
def test_a_longdouble_outside_float64_is_refused_without_a_warning():
    raw = np.ones((1, len(FEATURE_COLUMNS)), dtype=np.longdouble)
    raw[0, -1] = np.longdouble("1e400")
    with pytest.raises(ValueError, match="raw column Amount: not a finite number"):
        identity("raw_amount").apply(raw)

    # Too small for float64, it would become -0.0 there and pass as 0.
    raw[0, -1] = -np.longdouble("1e-4000")
    with pytest.raises(ValueError, match="raw column Amount: must be 0 or more"):
        identity("raw_amount").apply(raw)


# Fitting.


def test_the_fit_takes_its_numbers_from_the_train_rows_only():
    train = partition()
    for refused in (partition(role="validation"), partition(role="test"), train.features):
        with pytest.raises(TransformRefused, match="fitted on the train partition only"):
            fit_feature_transform("log_amount", refused)

    transform = fit_feature_transform("log_amount_daily_cycle", train)

    raw = train.features
    angle = 2 * np.pi * raw[:, 0] / 86400
    engineered = np.column_stack([raw[:, 1:29], np.log1p(raw[:, 29]), np.sin(angle), np.cos(angle)])
    np.testing.assert_allclose(transform.mean, engineered.mean(axis=0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(transform.scale, engineered.std(axis=0), rtol=1e-12)
    assert (transform.split_id, transform.train_rows) == (SPLIT_ID, 600)
    standardized = transform.apply(raw)
    np.testing.assert_allclose(standardized.mean(axis=0), 0.0, atol=1e-9)
    np.testing.assert_allclose(standardized.std(axis=0), 1.0, rtol=1e-9)
    # Validation rows with ten times the amounts keep the train scale, so they stand out.
    larger = [
        {**r, "Amount": r["Amount"] * 10} for r in make_transactions(200, fraud_count=20, seed=4)
    ]
    logged = fit_feature_transform("log_amount", train).apply(
        partition(larger, "validation").features
    )
    assert logged[:, 28].mean() > 1.0


def test_only_the_split_reader_makes_a_partition_so_relabelled_rows_are_not_fitted(frozen):
    training = frozen.training()
    validation = training.validation
    relabelled = {
        "validation as train": lambda: dataclasses.replace(validation, role="train"),
        "a copy of train": lambda: dataclasses.replace(training.train),
        "built by hand": lambda: PartitionData(
            role="train",
            split_id=validation.split_id,
            row_ids=validation.row_ids,
            features=validation.features,
            labels=validation.labels,
        ),
    }
    for make in relabelled.values():
        with pytest.raises(ValueError, match="issued only by read_training_partitions"):
            fit_feature_transform("log_amount", make())

    transform = fit_feature_transform("log_amount", training.train)

    assert (transform.split_id, transform.train_rows) == (frozen.split_id, 1200)


def test_the_same_train_rows_give_the_same_transform_in_any_memory_layout(tmp_path):
    values = partition().features
    c_order, f_order = np.ascontiguousarray(values), np.asfortranarray(values)
    assert f_order.flags.f_contiguous
    assert not f_order.flags.c_contiguous

    for feature_set in FEATURE_SETS:
        saved = []
        for name, layout in (("c", c_order), ("f", f_order)):
            transform = fit_feature_transform(feature_set, partition(features=layout))
            (tmp_path / feature_set / name).mkdir(parents=True)
            saved.append((transform, save_transform(transform, tmp_path / feature_set / name)))

        (c_fit, c_path), (f_fit, f_path) = saved
        assert f_fit.transform_id == c_fit.transform_id
        assert f_path.read_bytes() == c_path.read_bytes()
        # C-ordered rows still give the numbers they gave before, so old transform IDs hold.
        engineered = np.ascontiguousarray(features._engineer(feature_set, c_order))
        assert c_fit.mean == tuple(engineered.mean(axis=0).tolist())
        assert c_fit.scale == tuple(engineered.std(axis=0).tolist())


def test_the_fit_refuses_train_rows_it_cannot_scale():
    constant = [{**r, "Amount": 0.1} for r in TRAIN]
    with pytest.raises(TransformRefused, match="feature log1p_Amount is constant on train"):
        fit_feature_transform("log_amount", partition(constant))
    for rows in (TRAIN[:1], []):
        with pytest.raises(TransformRefused, match="at least 2 train rows"):
            fit_feature_transform("log_amount", partition(rows))
    fewer_ids = partition(row_ids=np.arange(len(TRAIN) - 1))
    with pytest.raises(TransformRefused, match="one row of the 30 raw columns per row ID"):
        fit_feature_transform("log_amount", fewer_ids)
    # log1p keeps the standardization finite, but 2 times this Amount is not a float64.
    huge = [{**r, "Amount": 1e308} if index == 0 else r for index, r in enumerate(TRAIN)]
    with pytest.raises(TransformRefused, match="the train range is too large to bound"):
        fit_feature_transform("log_amount", partition(huge))


# The train range.


def bounded(mean=1.0, distance=0.25, amount=10.0):
    """A raw_amount transform whose V train means are `mean` and V train distances `distance`."""
    return FeatureTransform(
        "raw_amount", SPLIT_ID, 2, (mean,) * 28 + (0.0,), (1.0,) * 29, amount, (distance,) * 28
    )


@pytest.mark.parametrize("feature_set", FEATURE_SETS)
def test_the_fit_records_the_train_range_and_every_train_row_is_inside_it(feature_set):
    train = partition()
    transform = fit_feature_transform(feature_set, train)

    v = train.features[:, 1:29]
    assert transform.max_amount == max(r["Amount"] for r in TRAIN)
    np.testing.assert_allclose(
        transform.max_v_distance, np.abs(v - v.mean(axis=0)).max(axis=0), rtol=1e-12
    )
    assert (transform.outside_train_range(train.features) == -1).all()


def test_the_endpoints_of_the_train_range_are_inside_and_the_next_floats_are_not():
    transform = bounded(mean=1.0, distance=0.25, amount=10.0)
    lower, upper = 1.0 - 5 * 0.25, 1.0 + 5 * 0.25
    beyond = [math.nextafter(lower, -math.inf), math.nextafter(upper, math.inf)]
    # abs(beyond[0] - 1.0) rounds to exactly 1.25, so only a check against the endpoint catches it.
    assert abs(beyond[0] - 1.0) == 5 * 0.25
    rows = [row(V3=lower), row(V3=upper), row(Amount=20.0)]
    rows += [row(V3=beyond[0]), row(V3=beyond[1]), row(Amount=math.nextafter(20.0, math.inf))]

    found = transform.outside_train_range(rows)

    v3, amount = FEATURE_COLUMNS.index("V3"), FEATURE_COLUMNS.index("Amount")
    assert found.tolist() == [-1, -1, -1, v3, v3, amount]


def test_amount_is_named_before_any_v_and_time_has_no_bound():
    transform = bounded()
    rows = [row(Amount=1e300, V1=-1e300, V28=1e300), row(V28=1e300, V2=-1e300), row(Time=1e300)]

    found = transform.outside_train_range(rows).tolist()

    assert found == [FEATURE_COLUMNS.index("Amount"), FEATURE_COLUMNS.index("V2"), -1]
    assert [transform.outside_train_range([r]).tolist() for r in rows] == [[i] for i in found]
    assert transform.outside_train_range(np.empty((0, 30))).tolist() == []
    with pytest.raises(ValueError, match="raw column Amount: must be 0 or more"):
        transform.outside_train_range([row(Amount=-1.0)])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"mean": (0.0,) * 28}, "mean must hold 29 numbers"),
        ({"mean": (True,) * 29}, "mean must hold 29 numbers"),
        ({"mean": (math.nan,) * 29}, "every mean must be a finite number"),
        ({"mean": (10**400,) * 29}, "every mean must be a finite number"),
        ({"scale": (*(1.0,) * 28, -1.0)}, "every scale must be a finite number above 0"),
        ({"max_amount": 0.0}, "max_amount must be a finite number above 0"),
        ({"max_amount": "1"}, "max_amount must be a finite number above 0"),
        ({"max_v_distance": (1.0,) * 29}, "max_v_distance must hold 28 numbers"),
        ({"max_v_distance": (*(1.0,) * 27, 0.0)}, "every max_v_distance must be a finite number"),
        ({"max_amount": 1e308}, "the train range is too large to bound"),
        ({"max_v_distance": (*(1.0,) * 27, 1e308)}, "the train range is too large to bound"),
        ({"train_rows": True}, "train_rows must be an integer of 2 or more"),
        ({"split_id": SPLIT_ID.upper()}, "split_id must be 64 lowercase hexadecimal"),
        ({"feature_set": "Time"}, "feature_set must be one of"),
    ],
)
def test_a_transform_needs_a_finite_mean_and_a_positive_scale_for_each_feature(change, message):
    fields = {
        "feature_set": "log_amount",
        "split_id": SPLIT_ID,
        "train_rows": 2,
        "mean": (0.0,) * 29,
        "scale": (1.0,) * 29,
        "max_amount": 1.0,
        "max_v_distance": (1.0,) * 28,
    }
    with pytest.raises(ValueError, match=message):
        FeatureTransform(**{**fields, **change})


# Saving and loading.


@pytest.mark.parametrize("feature_set", FEATURE_SETS)
def test_a_saved_transform_gives_the_same_features_after_loading(tmp_path, feature_set):
    transform = fit_feature_transform(feature_set, partition())

    path = save_transform(transform, tmp_path)
    loaded = load_transform(tmp_path, expected_id=transform.transform_id)

    assert path == tmp_path / TRANSFORM_NAME
    assert [entry.name for entry in tmp_path.iterdir()] == [TRANSFORM_NAME]
    assert loaded == transform
    assert json.loads(path.read_text(encoding="utf-8"))["features"] == list(transform.features)
    rows = partition(make_transactions(50, fraud_count=5, seed=9)).features
    rows[:3, 0] = (0.0, 86400.0, 172800.0)
    # V1 passes through unchanged, so a V1 equal to its train mean standardizes to exactly 0.0: the
    # one value where a difference only in the sign of zero can show.
    v1 = transform.features.index("V1")
    rows[3, FEATURE_COLUMNS.index("V1")] = transform.mean[v1]
    fitted = transform.apply(rows)

    assert fitted.view(np.uint64)[3, v1] == 0  # +0.0, not -0.0
    # Bit patterns, so a value that differs only in the sign of zero still fails.
    np.testing.assert_array_equal(loaded.apply(rows).view(np.uint64), fitted.view(np.uint64))


def test_fitting_the_same_train_rows_again_saves_the_same_bytes(tmp_path):
    paths = []
    for name in ("first", "second"):
        (tmp_path / name).mkdir()
        transform = fit_feature_transform("log_amount_daily_cycle", partition())
        paths.append(save_transform(transform, tmp_path / name))

    assert paths[0].read_bytes() == paths[1].read_bytes()
    assert digest(json.loads(paths[0].read_text(encoding="utf-8"))) == transform.transform_id


def edit_body(body, path, value):
    *parents, last = path
    for key in parents:
        body = body[key]
    if value is DELETE:
        del body[last]
    else:
        body[last] = value


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("feature_set",), "raw_amount", "its columns are not the feature set's"),
        (("features",), [*V_NAMES[::-1], "log1p_Amount"], "columns are not the feature"),
        (("input_columns",), list(FEATURE_COLUMNS[::-1]), "columns are not the feature set's"),
        (("note",), "x", "needs exactly the fields of format 2"),
        (("scale",), DELETE, "needs exactly the fields of format 2"),
        (("train_range",), DELETE, "needs exactly the fields of format 2"),
        (("fitted_on", "seed"), 1, "fitted_on needs exactly partition, split_id and rows"),
        (("train_range", "max_time"), 1.0, "train_range needs exactly max_amount and max_v"),
        (("train_range",), [], "train_range needs exactly max_amount and max_v_distance"),
        (("train_range", "max_amount"), 10, "the train range must be floats"),
        (("train_range", "max_v_distance", 0), 1, "the train range must be floats"),
        (("train_range", "max_v_distance"), [1.0], "max_v_distance must hold 28 numbers"),
        (("train_range", "max_amount"), 0.0, "max_amount must be a finite number above 0"),
        (("format",), 1, "not a transform of format 2"),
        (("format",), True, "not a transform of format 2"),
        (("format",), 2.0, "not a transform of format 2"),
        (("mean", 0), 0, "mean and scale must be lists of floats"),
        (("scale", 0), 0.0, "every scale must be a finite number above 0"),
        (("fitted_on", "partition"), "validation", "not fitted on a count of train rows"),
        (("fitted_on", "rows"), "600", "not fitted on a count of train rows"),
        (("fitted_on", "rows"), 1, "train_rows must be an integer of 2 or more"),
        (("fitted_on", "split_id"), SPLIT_ID.upper(), "split_id must be 64 lowercase"),
    ],
    ids=[
        "another set",
        "names out of order",
        "raw columns out of order",
        "an extra field",
        "a missing field",
        "no train range, as in format 1",
        "an extra fitted_on field",
        "an extra train_range field",
        "a train range that is not an object",
        "an int max_amount",
        "an int max_v_distance",
        "too few V distances",
        "a zero max_amount",
        "format 1",
        "format true",
        "format 2.0",
        "an int mean",
        "a zero scale",
        "fitted on validation",
        "rows as text",
        "one row",
        "an uppercase split ID",
    ],
)
def test_a_changed_file_is_refused_even_when_its_new_id_is_the_expected_one(
    tmp_path, path, value, message
):
    file = save_transform(fit_feature_transform("log_amount", partition()), tmp_path)
    body = json.loads(file.read_text(encoding="utf-8"))
    edit_body(body, path, value)
    body["transform_id"] = digest(body)
    file.write_text(json.dumps(body), encoding="utf-8")

    with pytest.raises(TransformRefused, match=message):
        load_transform(tmp_path, expected_id=body["transform_id"])


def test_a_changed_mean_is_refused_under_the_old_id_and_under_a_new_one(tmp_path):
    transform = fit_feature_transform("log_amount", partition())
    file = save_transform(transform, tmp_path)
    body = json.loads(file.read_text(encoding="utf-8"))
    body["mean"][28] += 1.0

    file.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(TransformRefused, match="its content does not match its transform_id"):
        load_transform(tmp_path, expected_id=transform.transform_id)

    body["transform_id"] = digest(body)
    file.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(TransformRefused, match="this is not the expected transform"):
        load_transform(tmp_path, expected_id=transform.transform_id)


def with_number(file, text):
    body = json.loads(file.read_text(encoding="utf-8"))
    body["mean"][0] = "@"
    file.write_text(json.dumps(body).replace('"@"', text), encoding="utf-8")


def symlink(file):
    copy = file.with_name("copy.json")
    copy.write_bytes(file.read_bytes())
    file.unlink()
    file.symlink_to(copy)


def folder(file):
    file.unlink()
    file.mkdir()


@pytest.mark.parametrize(
    ("arrange", "message"),
    [
        (lambda file: with_number(file, "NaN"), "not valid JSON of finite numbers"),
        (lambda file: with_number(file, "Infinity"), "not valid JSON of finite numbers"),
        (lambda file: with_number(file, "1e999"), "not valid JSON of finite numbers"),
        (lambda file: file.write_text('{"format": 1, "format": 1}'), "not valid JSON"),
        (lambda file: file.write_bytes(b"\xff"), "not valid JSON of finite numbers"),
        (lambda file: file.write_text("[" * 50000), "not valid JSON of finite numbers"),
        (lambda file: file.write_text("[]"), "needs exactly the fields of format 2"),
        (
            lambda file: file.write_text(" " * (MAX_TRANSFORM_BYTES + 1)),
            f"larger than {MAX_TRANSFORM_BYTES} bytes",
        ),
        (symlink, "cannot be opened as a regular file"),
        (lambda file: file.unlink(), "cannot be opened as a regular file"),
        (folder, "not a regular file"),
    ],
    ids=[
        "NaN",
        "Infinity",
        "1e999",
        "a repeated key",
        "not UTF-8",
        "deep nesting",
        "a list",
        "too large",
        "a symlink",
        "missing",
        "a folder",
    ],
)
def test_a_file_that_is_not_a_small_plain_json_transform_is_refused(tmp_path, arrange, message):
    transform = fit_feature_transform("log_amount", partition())
    arrange(save_transform(transform, tmp_path))

    with pytest.raises(TransformRefused, match=message):
        load_transform(tmp_path, expected_id=transform.transform_id)


def test_loading_needs_the_expected_id_from_outside_the_file(tmp_path):
    transform = fit_feature_transform("raw_amount", partition())
    save_transform(transform, tmp_path)
    good = transform.transform_id

    with pytest.raises(TypeError):
        load_transform(tmp_path)
    for bad in (None, "", good.upper(), good[:-1], int(good, 16)):
        with pytest.raises(TransformRefused, match="expected_id must be 64 lowercase hexadecimal"):
            load_transform(tmp_path, expected_id=bad)
        with pytest.raises(TransformRefused, match="expected_id must be 64 lowercase hexadecimal"):
            FeatureTransform.from_json(transform.to_json(), expected_id=bad)
    with pytest.raises(TransformRefused, match="this is not the expected transform"):
        load_transform(tmp_path, expected_id="0" * 64)
    assert FeatureTransform.from_json(transform.to_json(), expected_id=good) == transform


def test_a_failed_save_keeps_the_earlier_file_and_leaves_no_staging_file(tmp_path, monkeypatch):
    save_transform(fit_feature_transform("raw_amount", partition()), tmp_path)
    before = (tmp_path / TRANSFORM_NAME).read_bytes()

    def fail(source, destination):
        raise OSError("disk full")

    monkeypatch.setattr(features.os, "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        save_transform(fit_feature_transform("log_amount", partition()), tmp_path)

    assert [entry.name for entry in tmp_path.iterdir()] == [TRANSFORM_NAME]
    assert (tmp_path / TRANSFORM_NAME).read_bytes() == before
