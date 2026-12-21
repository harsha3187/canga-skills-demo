"""Tests for reading the frozen split: the manifest, the training partitions, the test and replay.

Each test freezes a synthetic split of 2000 rows with Time 0 to 1999, so train holds rows 0 to 1199,
validation rows 1200 to 1599 and test rows 1600 to 1999. One replay test starts Time later, so its
first test row falls on a day boundary. It also uses that row's V1 as the V1 mean, so that cell
standardizes to exactly zero.
"""

import dataclasses
import itertools
import json
import os
import re
import shutil

import numpy as np
import pytest

from fraud_detection.features import (
    FEATURE_SETS,
    SECONDS_PER_DAY,
    fit_feature_transform,
    load_transform,
    save_transform,
)
from fraud_detection.selection import (
    PartitionRows,
    Scorer,
    rank_finalists,
    score_validation,
    summarize_finalist,
)
from fraud_detection.splitting import partitions
from fraud_detection.splitting.partitions import (
    MAX_MANIFEST_BYTES,
    HeldOutEvaluation,
    SplitManifest,
    SplitRefused,
    evaluate_held_out_test,
    load_manifest,
    read_training_partitions,
)
from fraud_detection.splitting.replay import replay_labels, replay_sample
from fraud_detection.splitting.split import MANIFEST_NAME, ROLES
from fraud_detection.synthetic import FEATURE_COLUMNS

IDS = {"train": range(0, 1200), "validation": range(1200, 1600), "test": range(1600, 2000)}


class SumScore:
    """A stand-in checkpoint: fraud rows have larger V1 to V28, so their sum ranks them first."""

    def __init__(self):
        self.calls = 0

    def __call__(self, features):
        self.calls += 1
        return np.asarray(features)[:, 1:29].sum(axis=1)


def make_ranking(validation, approach="mlp", rows=None):
    rows = validation.rows_record() if rows is None else rows
    ticks = itertools.count(0.0, 1.0)
    runs = [
        score_validation(
            approach=approach,
            seed=seed,
            scorer=Scorer(f"{approach}-seed-{seed}", "logit", SumScore()),
            features=validation.features[: rows.rows],
            feature_row_ids=rows.row_ids,
            rows=rows,
            params={"hidden_units": 64},
            versions={"input": validation.split_id},
            clock=lambda: next(ticks),
        )
        for seed in (0, 1, 2)
    ]
    return rank_finalists([summarize_finalist(runs)])


def evaluate(frozen, training, approach="mlp"):
    ranking = make_ranking(training.validation, approach)
    scorer = Scorer(f"{approach}-seed-1", "logit", SumScore())
    return evaluate_held_out_test(
        frozen.manifest(), frozen.folders["test"], ranking=ranking, scorer=scorer
    )


def source_values(frozen, row_ids):
    return [[frozen.rows[i][column] for column in FEATURE_COLUMNS] for i in row_ids]


# The manifest.


def test_while_no_split_id_is_pinned_every_split_is_refused(frozen):
    with pytest.raises(SplitRefused, match="no split ID is pinned in FROZEN_SPLIT_ID yet"):
        load_manifest(frozen.folders["manifest"], split_id=None)
    with pytest.raises(ValueError, match="split_id must be 64 lowercase hexadecimal characters"):
        load_manifest(frozen.folders["manifest"], split_id=frozen.split_id.upper())
    with pytest.raises(ValueError, match="issued only by load_manifest"):
        SplitManifest(split_id=frozen.split_id, folder=frozen.folders["manifest"], entries={})


def test_a_manifest_edited_without_a_new_id_is_refused(frozen):
    frozen.rewrite_manifest(lambda m: m["partitions"]["train"].update(rows=1199), new_id=False)

    with pytest.raises(SplitRefused, match="its content does not match its split_id"):
        frozen.manifest()


def test_a_consistent_manifest_of_another_split_is_refused(frozen):
    frozen.rewrite_manifest(lambda m: m["partitions"]["train"].update(fraud_rows=1))

    with pytest.raises(SplitRefused, match="this is not the expected split"):
        frozen.manifest()


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda m: m.update(status="needs_review"), "not a frozen split of format 1"),
        (lambda m: m.update(format=2), "not a frozen split of format 1"),
        (lambda m: m["partitions"].pop("test"), "needs exactly the partitions train, valid"),
        (lambda m: m["partitions"]["train"].update(rows=1199), "do not add up to the source rows"),
        (lambda m: m["partitions"]["train"].update(rows=True), "train has a missing or invalid"),
        (lambda m: m["partitions"]["test"].update(file="x.csv"), "test has a missing or invalid"),
        (lambda m: m["partitions"]["validation"].pop("file_sha256"), "validation has a missing"),
    ],
)
def test_a_manifest_that_is_not_a_whole_frozen_split_is_refused_even_under_its_own_id(
    frozen, edit, message
):
    split_id = frozen.rewrite_manifest(edit)

    with pytest.raises(SplitRefused, match=message):
        frozen.manifest(split_id)


def with_counts(**changes):
    """Change partition counts, keeping legitimate_rows equal to rows minus fraud_rows."""

    def edit(manifest):
        for role, values in changes.items():
            partition = manifest["partitions"][role]
            partition.update(values)
            partition["legitimate_rows"] = partition["rows"] - partition["fraud_rows"]

    return edit


REVIEW = "it lists review reasons or problems"
METHOD = "its method is not the one this code writes"
CROSS = "cross_partition must hold its four counts, its three checked counts 0"
GUARDRAILS = "breaks the split's guardrails: "


# Train is 1200 rows with 243 fraud, validation 400 with 82, and test 400 with 75.
@pytest.mark.parametrize(
    ("edit", "message"),
    [
        pytest.param(lambda m: m.update(review=["x"]), REVIEW, id="a review reason"),
        pytest.param(lambda m: m.update(review=None), REVIEW, id="review null"),
        pytest.param(lambda m: m.update(problems=["x"]), REVIEW, id="a problem"),
        pytest.param(lambda m: m.update(problem_count=1), REVIEW, id="problem_count 1"),
        pytest.param(lambda m: m.update(problem_count=False), REVIEW, id="problem_count false"),
        pytest.param(
            lambda m: m["method"].update(min_evaluation_fraud_rows=1), METHOD, id="method 1 fraud"
        ),
        pytest.param(
            lambda m: m["method"].update(min_evaluation_fraud_rows=50.0), METHOD, id="method 50.0"
        ),
        pytest.param(
            lambda m: m["method"].update(order_column="Amount"), METHOD, id="method order Amount"
        ),
        pytest.param(
            lambda m: m["method"].update(time_groups_kept_whole=False),
            METHOD,
            id="method time groups not whole",
        ),
        pytest.param(
            lambda m: m["method"]["target_percent"].update(train=80, validation=10, test=10),
            METHOD,
            id="method target 80 10 10",
        ),
        pytest.param(
            lambda m: m["method"].update(max_share_deviation_percent=5),
            METHOD,
            id="method deviation 5",
        ),
        pytest.param(
            lambda m: m["method"].update(row_id="1-based position"), METHOD, id="method row_id"
        ),
        pytest.param(
            lambda m: m["cross_partition"].update(shared_times=1), CROSS, id="a shared time"
        ),
        pytest.param(
            lambda m: m["cross_partition"].update(shared_times=False), CROSS, id="cross false"
        ),
        pytest.param(lambda m: m.update(cross_partition={}), CROSS, id="no cross counts"),
        pytest.param(
            lambda m: m["cross_partition"].update(other_groups=0),
            CROSS,
            id="an extra cross count 0",
        ),
        pytest.param(
            lambda m: m["cross_partition"].pop("same_inputs_other_time_groups"),
            CROSS,
            id="no reported cross count",
        ),
        pytest.param(
            lambda m: m["cross_partition"].update(same_inputs_other_time_groups=-1),
            CROSS,
            id="a reported cross count -1",
        ),
        pytest.param(
            lambda m: m["source"].update(rows=2000.0),
            "the partitions do not add up to the source rows",
            id="source rows 2000.0",
        ),
        pytest.param(
            lambda m: m["partitions"]["validation"].update(legitimate_rows=0),
            "partition validation: legitimate_rows is not rows minus fraud_rows",
            id="legitimate_rows 0",
        ),
        pytest.param(
            lambda m: m["partitions"]["validation"].update(legitimate_rows=318.0),
            "partition validation: legitimate_rows is not rows minus fraud_rows",
            id="legitimate_rows 318.0",
        ),
        pytest.param(
            with_counts(validation={"fraud_rows": 2}),
            GUARDRAILS + "validation: 2 fraud rows, fewer than the 50 needed",
            id="2 fraud in validation",
        ),
        pytest.param(
            with_counts(test={"fraud_rows": 49}),
            GUARDRAILS + "test: 49 fraud rows, fewer than the 50 needed",
            id="49 fraud in test",
        ),
        pytest.param(
            with_counts(train={"fraud_rows": 0}),
            GUARDRAILS + "train: no fraud rows",
            id="no fraud in train",
        ),
        pytest.param(
            with_counts(validation={"fraud_rows": 400}),
            GUARDRAILS + "validation: no legitimate rows",
            id="only fraud in validation",
        ),
        pytest.param(
            with_counts(train={"rows": 1300}, validation={"rows": 300}),
            GUARDRAILS + "train: 65.00% of rows, more than 1 point from the 60% target;"
            " validation: 15.00% of rows, more than 1 point from the 20% target",
            id="shares 65 and 15",
        ),
    ],
)
def test_a_manifest_that_breaks_the_split_guardrails_is_refused_under_its_own_id(
    frozen, edit, message
):
    split_id = frozen.rewrite_manifest(edit)

    assert split_id != frozen.split_id
    with pytest.raises(SplitRefused, match=re.escape(f"{MANIFEST_NAME}: {message}")):
        frozen.manifest(split_id)


def test_a_frozen_manifest_with_warnings_still_loads(frozen):
    warning = "train: 1 groups of identical inputs have conflicting labels (2 rows); kept, flagged"
    split_id = frozen.rewrite_manifest(lambda m: m["warnings"].append(warning))

    assert frozen.manifest(split_id).split_id == split_id


@pytest.mark.parametrize(
    "replacement",
    ['"format": NaN,', '"format": 1e309,', '"format": 1, "format": 1,'],
    ids=["NaN", "a number too large for a float", "a repeated key"],
)
def test_a_manifest_that_is_not_plain_json_is_refused(frozen, replacement):
    path = frozen.path("manifest")
    text = path.read_text(encoding="utf-8")
    assert '"format": 1,' in text
    path.write_text(text.replace('"format": 1,', replacement), encoding="utf-8")

    with pytest.raises(SplitRefused, match="not valid JSON of finite numbers"):
        frozen.manifest()


@pytest.mark.parametrize(
    ("swap", "message"),
    [
        ("symlink", "cannot be opened as a regular file"),
        ("fifo", "not a regular file"),
        ("folder", "not a regular file"),
        ("too big", f"larger than {MAX_MANIFEST_BYTES} bytes"),
    ],
)
def test_a_manifest_that_is_not_a_small_regular_file_is_refused(frozen, swap, message):
    path = frozen.path("manifest")
    if swap == "symlink":
        path.rename(path.with_name("real.json"))
        path.symlink_to("real.json")
    elif swap == "fifo":
        path.unlink()
        os.mkfifo(path)
    elif swap == "folder":
        path.unlink()
        path.mkdir()
    else:
        path.write_bytes(b" " * (MAX_MANIFEST_BYTES + 1))

    with pytest.raises(SplitRefused, match=f"{MANIFEST_NAME}: {message}"):
        frozen.manifest()


# Train and validation.


def test_training_code_gets_train_and_validation_with_the_source_values_ids_and_labels(frozen):
    manifest = frozen.manifest()

    training = frozen.training(manifest)

    for role, part in (("train", training.train), ("validation", training.validation)):
        assert (part.role, part.split_id) == (role, frozen.split_id)
        assert part.row_ids.tolist() == list(IDS[role])
        assert part.features.tolist() == source_values(frozen, IDS[role])
        assert part.labels.tolist() == [frozen.rows[i]["Class"] for i in IDS[role]]
        assert int(part.labels.sum()) == manifest.entries[role].fraud_rows
        for array in (part.row_ids, part.features, part.labels):
            assert not array.flags.writeable
            with pytest.raises(ValueError, match="WRITEABLE"):
                array.setflags(write=True)
    record = training.validation.rows_record()
    assert (record.partition, record.split) == ("validation", frozen.split_id)
    assert record.sha256 == manifest.entries["validation"].records_sha256
    with pytest.raises(ValueError, match="train has no rows record"):
        training.train.rows_record()


@pytest.mark.parametrize(
    ("arrange", "folders", "message"),
    [
        (None, {"validation_folder": "test"}, "a folder given for training holds test.csv"),
        ("copy test.csv into train", {}, "a folder given for training holds test.csv"),
        (None, {"train_folder": "manifest"}, "must be different, none inside another"),
        (None, {"validation_folder": "train"}, "must be different, none inside another"),
        ("test.csv as validation.csv", {}, "validation.csv: (its size is not|does not match)"),
        ("append a row to train.csv", {}, "train.csv: its size is not the one in the manifest"),
        ("edit a cell of train.csv", {}, "train.csv: does not match the manifest's SHA-256"),
        ("symlink train.csv", {}, "train.csv: cannot be opened as a regular file"),
    ],
)
def test_training_reads_refuse_the_test_rows_and_changed_files(frozen, arrange, folders, message):
    train, validation, test = (frozen.path(role) for role in ROLES)
    if arrange == "copy test.csv into train":
        shutil.copy(test, train.with_name("test.csv"))
    elif arrange == "test.csv as validation.csv":
        shutil.copy(test, validation)
    elif arrange == "append a row to train.csv":
        with train.open("a", encoding="ascii") as stream:
            stream.write(train.read_text(encoding="ascii").splitlines()[-1] + "\n")
    elif arrange == "edit a cell of train.csv":
        data = train.read_bytes()
        start = data.index(b"\n0,0.0,") + len(b"\n0,0.0,")
        digit = b"8" if data[start : start + 1] == b"9" else b"9"
        train.write_bytes(data[:start] + digit + data[start + 1 :])
    elif arrange == "symlink train.csv":
        train.rename(train.with_name("real.csv"))
        train.symlink_to("real.csv")
    manifest = frozen.manifest()
    folders = {key: frozen.folders[name] for key, name in folders.items()}

    with pytest.raises(SplitRefused, match=message):
        frozen.training(manifest, **folders)


def swap_lines(first, second):
    def edit(lines):
        lines[first], lines[second] = lines[second], lines[first]
        return lines

    return edit


def set_cell(line, column, value):
    def edit(lines):
        cells = lines[line].split(",")
        cells[column] = value
        lines[line] = ",".join(cells)
        return lines

    return edit


def swap_labels(lines):
    fraud = next(i for i, line in enumerate(lines[1:], 1) if line.endswith(",1"))
    legitimate = next(i for i, line in enumerate(lines[1:], 1) if line.endswith(",0"))
    for index, label in ((fraud, "0"), (legitimate, "1")):
        lines[index] = lines[index][:-1] + label
    return lines


@pytest.mark.parametrize(
    ("edit", "message", "planted"),
    [
        (set_cell(1, 2, "nan"), "row 1, column V1: not a finite number", "nan"),
        (set_cell(1, 2, "1e999"), "row 1, column V1: not a finite number", "1e999"),
        (set_cell(1, 2, "7\u00e9"), "not ASCII", "7\u00e9"),
        (set_cell(1, 31, "2"), "row 1, column Class: label is not 0 or 1", None),
        (set_cell(1, 0, "00"), "row 1, column row_id: not a row ID", None),
        (set_cell(0, 0, "id"), "the header is not the partition columns", None),
        (lambda lines: [*lines[:1], lines[1].rsplit(",", 1)[0], *lines[2:]], "row 1 has 31", None),
        (swap_lines(1, 2), "row 2: row IDs are not increasing", None),
        (lambda lines: lines[:-1], "its row or fraud count is not the manifest's", None),
        (swap_labels, "its row IDs and labels are not the manifest's", None),
        (set_cell(1200, 1, "1500.0"), "train must end before validation starts", None),
    ],
)
def test_a_partition_rewritten_under_a_consistent_manifest_is_still_checked_row_by_row(
    frozen, edit, message, planted
):
    split_id = frozen.rewrite_partition("train", edit)
    manifest = frozen.manifest(split_id)

    with pytest.raises(SplitRefused, match=message) as refused:
        frozen.training(manifest)

    assert planted is None or planted not in str(refused.value)


# The held-out test.


def test_the_winner_is_scored_once_on_this_splits_test_rows(frozen):
    training = frozen.training()
    ranking = make_ranking(training.validation)
    score = SumScore()

    evaluation = evaluate_held_out_test(
        frozen.manifest(),
        frozen.folders["test"],
        ranking=ranking,
        scorer=Scorer("mlp-seed-1", "logit", score),
    )

    assert score.calls == 1
    assert evaluation.split_id == frozen.split_id
    assert evaluation.result.model_version == "mlp-seed-1"
    assert evaluation.test.row_ids.tolist() == list(IDS["test"])
    assert evaluation.test.features.tolist() == source_values(frozen, IDS["test"])
    assert evaluation.result.test_rows.sha256 == frozen.manifest().entries["test"].records_sha256
    for part in (training.train, training.validation):
        assert not np.intersect1d(part.row_ids, evaluation.test.row_ids).size
    with pytest.raises(ValueError, match="issued only by evaluate_held_out_test"):
        HeldOutEvaluation(result=evaluation.result, test=evaluation.test)
    with pytest.raises(ValueError, match="issued only by evaluate_held_out_test"):
        dataclasses.replace(evaluation)


# Setting shape in place is deprecated in NumPy 2.5, but still works, so a scorer can still do it.
@pytest.mark.filterwarnings("ignore:Setting the shape:DeprecationWarning")
def test_a_scorer_that_reshapes_its_input_leaves_the_rows_replay_reads(frozen):
    def reshape(features):
        scores = SumScore()(features)
        features.shape = (len(features), 6, 5)
        return scores

    evaluation = evaluate_held_out_test(
        frozen.manifest(),
        frozen.folders["test"],
        ranking=make_ranking(frozen.training().validation),
        scorer=Scorer("mlp-seed-1", "logit", reshape),
    )

    assert evaluation.test.features.shape == (len(IDS["test"]), len(FEATURE_COLUMNS))
    sample = replay_sample(evaluation, size=10)
    assert [list(row) for row in sample.features] == source_values(frozen, sample.row_ids)


@pytest.mark.parametrize(
    ("request_", "message"),
    [
        ("another checkpoint", "only the winner's median checkpoint may be scored on test"),
        ("another split's ranking", "the ranking was not built on this split's validation rows"),
        ("a ranking on fewer rows", "the ranking was not built on this split's validation rows"),
    ],
)
def test_a_refused_test_request_never_opens_test_csv(frozen, monkeypatch, request_, message):
    training = frozen.training()
    validation = training.validation
    rows = None
    if request_ == "another split's ranking":
        rows = PartitionRows(
            partition="validation",
            split="0" * 64,
            row_ids=validation.row_ids,
            labels=validation.labels,
        )
    elif request_ == "a ranking on fewer rows":
        rows = PartitionRows(
            partition="validation",
            split=frozen.split_id,
            row_ids=validation.row_ids[:300],
            labels=validation.labels[:300],
        )
    ranking = make_ranking(validation, rows=rows)
    score = SumScore()
    version = "mlp-seed-0" if request_ == "another checkpoint" else "mlp-seed-1"
    manifest = frozen.manifest()
    opened = []
    read = partitions._read_bounded

    def spy(path, **kwargs):
        opened.append(path.name)
        return read(path, **kwargs)

    monkeypatch.setattr(partitions, "_read_bounded", spy)

    with pytest.raises(SplitRefused, match=message):
        evaluate_held_out_test(
            manifest,
            frozen.folders["test"],
            ranking=ranking,
            scorer=Scorer(version, "logit", score),
        )

    assert (opened, score.calls) == ([], 0)


def test_the_test_step_takes_only_a_loaded_manifest_and_a_ranking(frozen):
    training = frozen.training()
    ranking = make_ranking(training.validation)
    scorer = Scorer("mlp-seed-1", "logit", SumScore())

    with pytest.raises(TypeError, match="manifest must come from load_manifest"):
        evaluate_held_out_test(object(), frozen.folders["test"], ranking=ranking, scorer=scorer)
    with pytest.raises(TypeError, match="takes a FinalistRanking"):
        evaluate_held_out_test(
            frozen.manifest(), frozen.folders["test"], ranking=None, scorer=scorer
        )
    with pytest.raises(TypeError, match="manifest must come from load_manifest"):
        read_training_partitions(
            object(),
            train_folder=frozen.folders["train"],
            validation_folder=frozen.folders["validation"],
        )


# Replay.


def test_replay_takes_the_same_half_fraud_rows_for_every_model_of_the_split(frozen):
    training = frozen.training()
    evaluation = evaluate(frozen, training)

    sample = replay_sample(evaluation, size=100)

    assert sample == replay_sample(evaluation, size=100)
    assert (sample.split_id, sample.model_version) == (frozen.split_id, "mlp-seed-1")
    assert sample.threshold == evaluation.result.threshold
    assert list(sample.row_ids) == sorted(sample.row_ids)
    assert set(sample.row_ids) <= set(IDS["test"])
    assert sum(replay_labels(evaluation, sample)) == 50
    assert [list(row) for row in sample.features] == source_values(frozen, sample.row_ids)
    payloads = sample.payloads()
    assert all(list(payload) == list(FEATURE_COLUMNS) for payload in payloads)
    assert payloads[0] == {
        column: frozen.rows[sample.row_ids[0]][column] for column in FEATURE_COLUMNS
    }
    assert "Class" not in json.dumps(dataclasses.asdict(sample))

    other = evaluate(frozen, training, approach="cnn")

    assert replay_sample(other, size=100).row_ids == sample.row_ids
    with pytest.raises(ValueError, match="the sample is not from this evaluation"):
        replay_labels(other, sample)


def test_replay_needs_the_held_out_evaluation_and_a_size_within_the_test_rows(frozen):
    evaluation = evaluate(frozen, frozen.training())

    with pytest.raises(TypeError, match="needs the HeldOutEvaluation"):
        replay_sample(evaluation.result, size=10)
    for size in (1, len(IDS["test"]) + 1, True, 2.0):
        with pytest.raises(ValueError, match="size must be an integer from 2 to 400"):
            replay_sample(evaluation, size=size)

    everything = replay_sample(evaluation, size=len(IDS["test"]))

    assert everything.row_ids == tuple(IDS["test"])
    assert sum(replay_labels(evaluation, everything)) == int(evaluation.test.labels.sum())
    assert sum(replay_labels(evaluation, replay_sample(evaluation, size=2))) == 1


@pytest.mark.parametrize(
    "tamper",
    [
        lambda sample: {"features": ((0.0,) * 30, *sample.features[1:])},
        lambda sample: {"row_ids": (0, *sample.row_ids[1:])},
        lambda sample: {"row_ids": (*sample.row_ids[:-1], 2000)},
    ],
    ids=["changed features", "a train row ID", "an unknown row ID"],
)
def test_replay_labels_refuse_a_changed_sample(frozen, tamper):
    evaluation = evaluate(frozen, frozen.training())
    sample = replay_sample(evaluation, size=20)

    with pytest.raises(ValueError, match="the sample's rows are not this evaluation's test rows"):
        replay_labels(evaluation, dataclasses.replace(sample, **tamper(sample)))


# Features.


@pytest.mark.parametrize("feature_set", FEATURE_SETS)
@pytest.mark.parametrize("frozen", [SECONDS_PER_DAY - IDS["test"].start], indirect=True)
def test_one_replayed_payload_gets_the_features_its_test_row_got_in_the_batch(
    frozen, tmp_path, feature_set
):
    training = frozen.training()
    fitted = fit_feature_transform(feature_set, training.train)
    # V1 passes through unchanged, so a V1 mean equal to the first test row's V1 standardizes that
    # cell to exactly 0.0: the one value where a difference only in the sign of zero can show.
    v1 = fitted.features.index("V1")
    mean = list(fitted.mean)
    mean[v1] = frozen.rows[IDS["test"].start]["V1"]
    zeroed = dataclasses.replace(fitted, mean=tuple(mean))
    model = tmp_path / "model"
    model.mkdir()
    save_transform(zeroed, model)
    transform = load_transform(model, expected_id=zeroed.transform_id)
    batches = []

    def score(raw):
        batches.append(transform.apply(raw))
        return batches[-1][:, :28].sum(axis=1)

    evaluation = evaluate_held_out_test(
        frozen.manifest(),
        frozen.folders["test"],
        ranking=make_ranking(training.validation),
        scorer=Scorer("mlp-seed-1", "logit", score),
    )
    sample = replay_sample(evaluation, size=len(IDS["test"]))
    one_at_a_time = [transform.apply_payloads([payload])[0] for payload in sample.payloads()]

    assert sample.row_ids[0] == IDS["test"].start
    assert sample.payloads()[0]["Time"] == SECONDS_PER_DAY
    assert len(batches) == 1
    assert batches[0].shape == (len(IDS["test"]), fitted.n_features)
    position = {row_id: index for index, row_id in enumerate(evaluation.test.row_ids.tolist())}
    in_batch = batches[0][[position[row_id] for row_id in sample.row_ids]]
    assert in_batch.view(np.uint64)[0, v1] == 0  # +0.0, not -0.0
    # Bit patterns, so a value that differs only in the sign of zero still fails.
    np.testing.assert_array_equal(np.array(one_at_a_time).view(np.uint64), in_batch.view(np.uint64))
