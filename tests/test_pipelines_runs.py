import hashlib
import json
import os

import numpy as np
import pytest
import torch

from fraud_detection import autoencoder
from fraud_detection.features import FEATURE_SETS, RAW_COLUMNS
from fraud_detection.ingestion import source
from fraud_detection.pipelines import __main__ as cli
from fraud_detection.pipelines import runs
from fraud_detection.pipelines.plan import PRETRAINED_RUN, Choices, resolve
from fraud_detection.pipelines.runs import (
    MODEL_NAME,
    RUN_FILES,
    RUN_NAME,
    Lineage,
    RunRefused,
    job_lineage,
    load_run,
    train_run,
)
from fraud_detection.pipelines.tracking import job_run
from fraud_detection.selection import score_validation
from fraud_detection.splitting import split

SCREEN = "screen-raw_amount-standard"
CHOSEN = Choices(feature_set="raw_amount", imbalance="standard")
ENCODER_RUN = "compare-encoder_classifier"


class Job:
    """Trains runs of the plan on the synthetic frozen split, two epochs each."""

    def __init__(self, frozen, mlflow, tmp_path):
        self.frozen, self.mlflow, self.root = frozen, mlflow, tmp_path / "runs"
        self.lineage = Lineage("a" * 40, "b" * 64, "c" * 64, frozen.split_id)

    def folder(self, run_id):
        return self.root / run_id

    def train(self, run_id, choices=None, *, pretrained=None, started=0.0, clock=lambda: 0.0):
        with job_run(self.mlflow, self.lineage.to_json()) as payloads:
            return train_run(
                run_id,
                choices=choices,
                lineage=self.lineage,
                manifest_folder=self.frozen.folders["manifest"],
                train_folder=self.frozen.folders["train"],
                validation_folder=self.frozen.folders["validation"],
                pretrained_folder=pretrained and self.folder(pretrained),
                out_folder=self.folder(run_id),
                payloads=payloads,
                started=started,
                clock=clock,
            )

    def load(self, run_id, choices=None, *, transform_id=None, lineage=None):
        if transform_id is None:
            record = json.loads((self.folder(run_id) / RUN_NAME).read_text())
            transform_id = record["transform_id"]
        return load_run(
            self.folder(run_id),
            resolve(run_id, choices),
            lineage or self.lineage,
            transform_id=transform_id,
        )


@pytest.fixture
def job(frozen, fake_mlflow, tmp_path, monkeypatch):
    monkeypatch.setattr(runs, "EPOCHS", 2)
    return Job(frozen, fake_mlflow, tmp_path)


@pytest.fixture
def screened(job):
    job.train(SCREEN)
    return job


def test_a_run_folder_holds_the_model_its_transform_and_its_record(screened):
    folder = screened.folder(SCREEN)
    record = json.loads((folder / RUN_NAME).read_text())
    weights = (folder / MODEL_NAME).read_bytes()
    sha256 = hashlib.sha256(weights).hexdigest()
    assert sorted(os.listdir(folder)) == sorted(RUN_FILES)
    assert record["format"] == "fraud-run/2"
    assert record["spec"] == resolve(SCREEN).to_json()
    assert record["lineage"] == screened.lineage.to_json()
    assert record["component"] == {"name": "fraud_train", "version": "1"}
    assert record["model"] == {
        "sha256": sha256,
        "size_bytes": len(weights),
        "version": f"{SCREEN}-{sha256[:12]}",
        "score_kind": "logit",
    }
    assert record["training"]["max_epochs"] == 2
    assert record["training"]["stopped_for_time"] is False
    assert record["training"]["diverged"] is False
    assert screened.load(SCREEN).diverged is False
    tracked = screened.mlflow.named(SCREEN)
    assert tracked["status"] == "FINISHED"
    assert record["mlflow_run_id"] in screened.mlflow.runs
    assert tracked["tags"]["report_complete"] == "true"
    assert tracked["params"]["version_code"] == "a" * 40
    assert (
        tracked["artifacts"]["validation_report.json"]["model_version"] == f"{SCREEN}-{sha256[:12]}"
    )


def test_a_loaded_run_scores_validation_exactly_as_its_job_did(screened, frozen):
    loaded = screened.load(SCREEN)
    record = loaded.record
    validation = frozen.training().validation
    again = score_validation(
        approach=SCREEN,
        seed=0,
        scorer=loaded.scoring_model().scorer(),
        features=validation.features,
        feature_row_ids=validation.row_ids,
        rows=validation.rows_record(),
        params=loaded.spec.params(),
        versions=screened.lineage.versions(loaded.transform.transform_id),
    )
    assert again.model_version == record["model"]["version"]
    assert again.evaluation.average_precision == record["validation"]["average_precision"]
    assert again.threshold_choice.threshold == record["validation"]["threshold"]
    assert record["validation"]["refused_rows"] == again.refusals.rows == 0
    assert not loaded.model.training


def test_a_job_that_fails_before_its_report_leaves_no_run_record(job, monkeypatch):
    def fail(tracker, result):
        raise RuntimeError("the tracking server went away")

    monkeypatch.setattr(runs, "log_validation_run", fail)
    with pytest.raises(RuntimeError, match="went away"):
        job.train(SCREEN)
    assert not (job.folder(SCREEN) / RUN_NAME).exists()
    assert job.mlflow.named(SCREEN)["status"] == "FAILED"
    with pytest.raises(RunRefused, match="did not finish"):
        job.load(SCREEN, transform_id="0" * 64)


def _train_command(job, monkeypatch, capsys):
    monkeypatch.setattr(cli, "use_job_threads", lambda: None)
    monkeypatch.setattr(cli, "job_lineage", lambda *_: job.lineage)
    folders = [
        f"--{role}={job.frozen.folders[role]}" for role in ("manifest", "train", "validation")
    ]
    lineage = [f"--code-commit={'a' * 40}", f"--environment-sha256={'b' * 64}"]
    argv = ["train", f"--run-id={SCREEN}", *lineage, *folders, f"--run-out={job.folder(SCREEN)}"]
    code = cli.main(argv, load=lambda: job.mlflow, clock=lambda: 0.0)
    out, err = capsys.readouterr()
    return code, out.splitlines(), err


def test_a_run_that_diverges_keeps_its_best_finished_epoch_and_says_so(
    job, diverge, monkeypatch, capsys
):
    diverging = diverge(2)
    code, out, err = _train_command(job, monkeypatch, capsys)
    assert (code, err) == (0, "")
    record = json.loads((job.folder(SCREEN) / RUN_NAME).read_text())
    training = record["training"]
    assert (training["max_epochs"], training["epochs"], training["best_epoch"]) == (2, 1, 1)
    assert training["diverged"] is True
    assert training["stopped_early"] is False
    assert training["stopped_for_time"] is False
    assert out == [
        f"run: {SCREEN}; model {record['model']['version']}",
        "epochs: best 1; stopped early: False; stopped for time: False; diverged: True",
        "warning: training diverged in epoch 2; the run keeps its best finite epoch, 1, and"
        " selection ranks it with a warning",
        f"validation average precision: {record['validation']['average_precision']:.6f}",
    ]
    loaded = job.load(SCREEN)
    assert loaded.diverged is True
    # The saved weights are the ones epoch 1 ended with, not the ones epoch 2 diverged from.
    weights = loaded.model.state_dict()
    assert len(diverging.ended) == 1
    assert all(torch.equal(weights[name], value) for name, value in diverging.ended[0].items())
    assert not all(torch.equal(weights[name], value) for name, value in diverging.dropped.items())


def test_a_run_that_diverges_in_its_first_epoch_fails_its_job_plainly(
    job, diverge, monkeypatch, capsys
):
    diverge(1)
    code, out, err = _train_command(job, monkeypatch, capsys)
    assert (code, out) == (1, [])
    assert err == (
        "error: training diverged in the first epoch: the training loss stopped being finite,"
        " so there is no best epoch to keep\n"
    )
    assert not (job.folder(SCREEN) / RUN_NAME).exists()
    with pytest.raises(RunRefused, match="did not finish"):
        job.load(SCREEN, transform_id="0" * 64)


def _flip_a_weight_byte(folder, record):
    data = bytearray((folder / MODEL_NAME).read_bytes())
    data[-10] ^= 1
    (folder / MODEL_NAME).write_bytes(bytes(data))


def _link_the_model(folder, record):
    os.rename(folder / MODEL_NAME, folder / "elsewhere.pt")
    os.symlink(folder / "elsewhere.pt", folder / MODEL_NAME)


def _edit(change):
    def edit(folder, record):
        change(record)
        (folder / RUN_NAME).write_text(json.dumps(record))

    return edit


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        (_flip_a_weight_byte, "recorded SHA-256"),
        (_link_the_model, "regular file"),
        (_edit(lambda r: r["spec"].update(learning_rate=0.01)), "plan's settings"),
        (_edit(lambda r: r["lineage"].update(code_commit="f" * 40)), "lineage"),
        (_edit(lambda r: r["training"].update(max_epochs=50)), "2 epochs"),
        (_edit(lambda r: r["training"].update(stopped_for_time="no")), "training section"),
        (_edit(lambda r: r["training"].pop("diverged")), "training section"),
        (_edit(lambda r: r["training"].update(diverged=True)), "training section"),
        (
            _edit(
                lambda r: r["training"].update(
                    diverged=True, stopped_early=True, epochs=1, best_epoch=1
                )
            ),
            "training section",
        ),
        (
            _edit(lambda r: r["training"].update(diverged=True, epochs=0, best_epoch=0)),
            "training section",
        ),
        (_edit(lambda r: r.update(format="fraud-run/1")), "not a run record of fraud-run/2"),
        (_edit(lambda r: r["component"].update(version="2")), "fraud_train"),
        (_edit(lambda r: r["model"].update(size_bytes=10)), "regular file|size"),
        (_edit(lambda r: r.update(mlflow_run_id="../x")), "MLflow run ID"),
    ],
)
def test_a_changed_run_folder_is_refused(screened, tamper, message):
    folder = screened.folder(SCREEN)
    record = json.loads((folder / RUN_NAME).read_text())
    tamper(folder, record)
    with pytest.raises(RunRefused, match=message):
        screened.load(SCREEN, transform_id=record["transform_id"])


def test_a_run_is_refused_for_another_transform_or_lineage(screened):
    with pytest.raises(RunRefused, match="feature transform"):
        screened.load(SCREEN, transform_id="0" * 64)
    other = Lineage("a" * 40, "d" * 64, "c" * 64, screened.lineage.split_id)
    with pytest.raises(RunRefused, match="lineage"):
        screened.load(SCREEN, lineage=other)


def test_a_record_with_a_repeated_key_is_refused(screened):
    path = screened.folder(SCREEN) / RUN_NAME
    record = json.loads(path.read_text())
    path.write_text(json.dumps(record)[:-1] + ', "run_id": "x"}')
    with pytest.raises(RunRefused, match="not valid JSON"):
        screened.load(SCREEN, transform_id=record["transform_id"])


def test_an_encoder_classifier_fine_tunes_the_compared_autoencoder(job):
    job.train("compare-autoencoder", CHOSEN)
    record = job.train("compare-encoder_classifier", CHOSEN, pretrained="compare-autoencoder")
    assert record["pretrained"] == "compare-autoencoder"
    assert job.load("compare-autoencoder", CHOSEN).score_kind == "reconstruction_error"
    loaded = job.load("compare-encoder_classifier", CHOSEN)
    assert loaded.score_kind == "logit"
    assert loaded.model_version == record["model"]["version"]


def test_an_encoder_classifier_needs_the_pretrained_run(job):
    with pytest.raises(RunRefused, match="compare-autoencoder"):
        job.train("compare-encoder_classifier", CHOSEN)


def test_an_encoder_classifier_refuses_an_autoencoder_that_stopped_for_time(job, monkeypatch):
    clock = {"now": 0.0}
    original = autoencoder.predict_anomaly_scores

    def slow_validation(*arguments, **keywords):
        clock["now"] += 2000.0
        return original(*arguments, **keywords)

    monkeypatch.setattr(autoencoder, "predict_anomaly_scores", slow_validation)
    record = job.train("compare-autoencoder", CHOSEN, clock=lambda: clock["now"])
    assert record["training"]["stopped_for_time"] is True
    assert record["training"]["epochs"] == 1
    with pytest.raises(RunRefused, match="stopped for time"):
        job.train("compare-encoder_classifier", CHOSEN, pretrained="compare-autoencoder")


def outside_validation_rows(rows):
    """Put three validation rows (Time 1200 to 1599) out of what scoring accepts; return them.

    A legitimate row's Amount is 1e300, too large for float32 once standardized under raw_amount.
    A fraud row's is 3 times the largest Amount. Both are outside the train range (D-123) under
    every feature set. A second legitimate row moves to Time 43200, half a day after the train
    rows: it is inside the train range, but under log_amount_daily_cycle its Time_day_cos is more
    than 1000 train standard deviations out (D-45). The test rows move a day later, so the split
    keeps that row in validation.
    """
    largest = max(row["Amount"] for row in rows)
    validation = rows[1200:1600]
    huge, moved = [row for row in validation if row["Class"] == 0][:2]
    fraud = next(row for row in validation if row["Class"] == 1)
    huge["Amount"], fraud["Amount"], moved["Time"] = 1e300, 3 * largest, 43200.0
    for row in rows[1600:]:
        row["Time"] += 86400.0
    return [huge, fraud, moved]


def model_input(transform, row):
    """The float32 features the model would be given for a raw row, or None if apply refuses it."""
    try:
        features = transform.apply([[row[column] for column in RAW_COLUMNS]])
    except ValueError:
        return None
    return features.astype(np.float32)[0]


def given_to_model(inputs, transform, row):
    """Whether the row's float32 features are a row of any input the model was given."""
    features = model_input(transform, row)
    return features is not None and bool((np.concatenate(inputs) == features).all(axis=1).any())


@pytest.mark.parametrize(
    "run_ids",
    [*([f"screen-{name}-standard"] for name in FEATURE_SETS), [PRETRAINED_RUN, ENCODER_RUN]],
    ids=[*FEATURE_SETS, "autoencoder-then-encoder_classifier"],
)
def test_validation_rows_outside_the_train_range_never_reach_the_model_and_are_counted(
    run_ids, edited_frozen, fake_mlflow, tmp_path, monkeypatch
):
    monkeypatch.setattr(runs, "EPOCHS", 2)
    job = Job(edited_frozen(outside_validation_rows), fake_mlflow, tmp_path)
    huge, fraud, moved = job.frozen.edited
    scored = next(row for row in job.frozen.rows[1200:1600] if row not in job.frozen.edited)
    inputs = []

    def watched(train):
        def watching(model, *arguments, **keywords):
            # Every forward call, training batches and validation scoring alike, until the job ends.
            model.register_forward_pre_hook(
                lambda _, given: inputs.append(given[0].detach().numpy().copy())
            )
            return train(model, *arguments, **keywords)

        return watching

    monkeypatch.setattr(runs, "train_model", watched(runs.train_model))
    monkeypatch.setattr(runs, "pretrain_autoencoder", watched(runs.pretrain_autoencoder))

    for run_id in run_ids:
        choices = None if run_id.startswith("screen-") else CHOSEN
        pretrained = PRETRAINED_RUN if run_id == ENCODER_RUN else None
        record = job.train(run_id, choices, pretrained=pretrained)
        transform = job.load(run_id, choices).transform
        refused = [huge, fraud, *([moved] if "Time_day_cos" in transform.features else [])]
        assert given_to_model(inputs, transform, scored)
        # Under raw_amount the 1e300 row has no float32 features: the run finishing is the proof.
        assert not any(given_to_model(inputs, transform, row) for row in refused)
        assert record["validation"]["refused_rows"] == len(refused)
        # The kept epoch's AP counted the refused rows as flagged, as the reported AP does.
        assert (
            record["training"]["best_validation_average_precision"]
            == record["validation"]["average_precision"]
        )
        inputs.clear()


def test_only_a_classifier_run_can_record_that_it_diverged(screened):
    screened.train("compare-autoencoder", CHOSEN)
    for run_id in (SCREEN, "compare-autoencoder"):
        path = screened.folder(run_id) / RUN_NAME
        record = json.loads(path.read_text())
        # A run that diverged in epoch 2 and kept epoch 1.
        record["training"].update(diverged=True, stopped_early=False, epochs=1, best_epoch=1)
        path.write_text(json.dumps(record))
    assert screened.load(SCREEN).diverged is True
    with pytest.raises(RunRefused, match="training section"):
        screened.load("compare-autoencoder", CHOSEN)


def test_a_job_with_no_training_time_left_is_refused_before_training(job, monkeypatch):
    monkeypatch.setattr(runs, "_train", lambda *a: pytest.fail("trained"))
    with pytest.raises(RunRefused, match="no training time"):
        job.train(SCREEN, started=-3000.0)
    assert not (job.folder(SCREEN) / RUN_NAME).exists()


def test_a_later_stage_needs_the_earlier_choices(job):
    with pytest.raises(ValueError, match="feature set"):
        job.train("compare-transformer")
    assert not job.folder("compare-transformer").exists()


def test_the_output_folder_must_be_new_and_apart_from_the_inputs(screened, frozen):
    with pytest.raises(RunRefused, match="already holds"):
        screened.train(SCREEN)
    with (
        pytest.raises(RunRefused, match="apart"),
        job_run(screened.mlflow, screened.lineage.to_json()) as payloads,
    ):
        train_run(
            SCREEN,
            choices=None,
            lineage=screened.lineage,
            manifest_folder=frozen.folders["manifest"],
            train_folder=frozen.folders["train"],
            validation_folder=frozen.folders["validation"],
            pretrained_folder=None,
            out_folder=frozen.folders["train"] / "out",
            payloads=payloads,
            started=0.0,
        )


def test_the_lineage_uses_the_pins_in_code_and_refuses_without_them(monkeypatch):
    monkeypatch.setattr(source, "KAGGLE_V3_SHA256", None)
    monkeypatch.setattr(split, "FROZEN_SPLIT_ID", "e" * 64)
    with pytest.raises(RunRefused, match="KAGGLE_V3_SHA256"):
        job_lineage("a" * 40, "b" * 64)
    monkeypatch.setattr(source, "KAGGLE_V3_SHA256", "C" * 64)
    monkeypatch.setattr(split, "FROZEN_SPLIT_ID", None)
    with pytest.raises(RunRefused, match="FROZEN_SPLIT_ID"):
        job_lineage("a" * 40, "b" * 64)
    monkeypatch.setattr(split, "FROZEN_SPLIT_ID", "e" * 64)
    assert job_lineage("a" * 40, "b" * 64) == Lineage("a" * 40, "b" * 64, "c" * 64, "e" * 64)
    versions = job_lineage("a" * 40, "b" * 64).versions("f" * 64)
    assert versions == {
        "input": "e" * 64,
        "code": "a" * 40,
        "environment": "b" * 64,
        "data": "c" * 64,
        "transform": "f" * 64,
    }


@pytest.mark.parametrize("commit", ["a" * 39, "A" * 40, "g" * 40, None])
def test_a_lineage_needs_a_full_commit_hash(commit):
    with pytest.raises(RunRefused, match="commit"):
        Lineage(commit, "b" * 64, "c" * 64, "e" * 64)


def test_loading_a_run_leaves_the_global_random_state_alone(screened):
    import torch

    before = torch.random.get_rng_state()
    screened.load(SCREEN)
    assert np.array_equal(before.numpy(), torch.random.get_rng_state().numpy())
