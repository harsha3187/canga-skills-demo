import hashlib
import json
import os

import numpy as np
import pytest

from fraud_detection import autoencoder
from fraud_detection.ingestion import source
from fraud_detection.pipelines import runs
from fraud_detection.pipelines.plan import Choices, resolve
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
