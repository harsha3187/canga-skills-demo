"""Train one planned run into a run folder, and load run folders back (#25).

A run folder holds three files:

- `model.pt`: the trained weights, as a PyTorch state dict;
- `feature_transform.json`: the feature transform fitted on train (see `features.py`);
- `run.json`: the run's settings, lineage, the checkpoint's SHA-256 and how training ended:
  whether it stopped early, stopped for time or diverged.

`run.json` is written last, so a folder without it comes from a job that did not finish. For
example, a job killed while saving `model.pt` leaves no `run.json`, and the next selection step
refuses the folder.

`load_run` trusts nothing in a folder until it has checked it: `run.json` must hold the settings the
plan gives that run ID and the caller's lineage, `model.pt` must have the SHA-256 that `run.json`
records, and the transform must have the ID the caller expects. The model is rebuilt from the
plan's settings, never from names in a file, and the weights are read with
`torch.load(weights_only=True)`.
"""

import contextlib
import hashlib
import io
import json
import os
import re
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from fraud_detection.autoencoder import (
    EncoderClassifier,
    PretrainingConfig,
    PretrainingResult,
    build_autoencoder,
    build_encoder_classifier,
    predict_anomaly_scores,
    pretrain_autoencoder,
)
from fraud_detection.features import (
    TRANSFORM_NAME,
    FeatureTransform,
    fit_feature_transform,
    load_transform,
    save_transform,
)
from fraud_detection.models import build_model
from fraud_detection.pipelines.plan import (
    MAX_RUN_MINUTES,
    PRETRAINED_RUN,
    RESERVE_MINUTES,
    THREADS,
    UNSUPERVISED_MODEL,
    Choices,
    RunSpec,
    resolve,
)
from fraud_detection.pipelines.tracking import Payloads
from fraud_detection.reporting import log_validation_run
from fraud_detection.scoring import ScoringModel, screen_rows
from fraud_detection.selection import RunResult, score_validation
from fraud_detection.splitting.partitions import (
    SplitRefused,
    TrainingPartitions,
    _read_bounded,
    _refuse_constant,
    _unique_keys,
    load_manifest,
    read_training_partitions,
)
from fraud_detection.splitting.split import folders_overlap
from fraud_detection.training import MAX_EPOCHS, TrainingConfig, predict_logits, train_model

RUN_FORMAT = "fraud-run/2"
RUN_NAME = "run.json"
MODEL_NAME = "model.pt"
RUN_FILES = (MODEL_NAME, TRANSFORM_NAME, RUN_NAME)
MAX_JSON_BYTES = 1 << 20
MAX_MODEL_BYTES = 1 << 26
# The Azure ML components, by job kind. A run folder records the training component it came from.
COMPONENTS = {
    "train": ("fraud_train", "1"),
    "select": ("fraud_select", "1"),
    "evaluate": ("fraud_evaluate", "1"),
    "publish": ("fraud_publish", "1"),
}
# The epochs every run is planned with. Only tests lower it, to keep them fast.
EPOCHS = MAX_EPOCHS
_HEX40 = re.compile(r"[0-9a-f]{40}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_MLFLOW_RUN_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
_FLAGS = ("stopped_early", "stopped_for_time", "diverged")


class RunRefused(Exception):
    """A run could not be trained or loaded as asked. The message is safe to show."""


@dataclass(frozen=True)
class Lineage:
    """What every job's result depends on, besides its own settings.

    `code_commit` and `environment_sha256` come from the driver. The data checksum and split ID
    are the values pinned in code: `ingestion.source.KAGGLE_V3_SHA256` and
    `splitting.split.FROZEN_SPLIT_ID`.
    """

    code_commit: str
    environment_sha256: str
    data_sha256: str
    split_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.code_commit, str) or not _HEX40.fullmatch(self.code_commit):
            raise RunRefused("the code commit must be 40 lowercase hexadecimal characters")
        for name in ("environment_sha256", "data_sha256", "split_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not _HEX64.fullmatch(value):
                raise RunRefused(f"{name} must be 64 lowercase hexadecimal characters")

    def to_json(self) -> dict[str, str]:
        return {
            "code_commit": self.code_commit,
            "environment_sha256": self.environment_sha256,
            "data_sha256": self.data_sha256,
            "split_id": self.split_id,
        }

    def versions(self, transform_id: str) -> dict[str, str]:
        """The `versions` of a `selection.RunResult`, logged to MLflow as `version_*` params."""
        return {
            "input": self.split_id,
            "code": self.code_commit,
            "environment": self.environment_sha256,
            "data": self.data_sha256,
            "transform": transform_id,
        }


def job_lineage(code_commit: str, environment_sha256: str) -> Lineage:
    """The lineage of a job built from this commit, refused while a pin is missing.

    The pins are read when this is called, so no command line can choose another split.
    """
    from fraud_detection.ingestion import source
    from fraud_detection.splitting import split

    if source.KAGGLE_V3_SHA256 is None:
        raise RunRefused("no data digest is pinned in KAGGLE_V3_SHA256 yet")
    if split.FROZEN_SPLIT_ID is None:
        raise RunRefused("no split ID is pinned in FROZEN_SPLIT_ID yet")
    return Lineage(
        code_commit=code_commit,
        environment_sha256=environment_sha256,
        data_sha256=source.KAGGLE_V3_SHA256.lower(),
        split_id=split.FROZEN_SPLIT_ID,
    )


def read_partitions(
    lineage: Lineage, *, manifest_folder: Path, train_folder: Path, validation_folder: Path
) -> TrainingPartitions:
    """Train and validation of the pinned split, checked against its manifest."""
    manifest = load_manifest(Path(manifest_folder), split_id=lineage.split_id)
    return read_training_partitions(
        manifest, train_folder=Path(train_folder), validation_folder=Path(validation_folder)
    )


def read_bytes(path: Path, *, limit: int) -> bytes:
    """Read a regular file of at most limit bytes, never through a link."""
    try:
        return _read_bounded(Path(path), limit=limit)
    except SplitRefused as error:
        raise RunRefused(str(error)) from None


def read_json(path: Path, *, limit: int = MAX_JSON_BYTES) -> Any:
    """Read strict JSON from a regular file: no repeated keys, NaN or infinity."""
    data = read_bytes(path, limit=limit)
    try:
        return json.loads(
            data.decode("utf-8"), parse_constant=_refuse_constant, object_pairs_hook=_unique_keys
        )
    except (ValueError, RecursionError):
        raise RunRefused(f"{Path(path).name}: not valid JSON") from None


def write_atomic(folder: Path, name: str, data: bytes) -> Path:
    """Write data to folder/name through a synced staging file and a rename."""
    folder = Path(folder)
    descriptor, staging = tempfile.mkstemp(dir=folder, prefix=f".{name}.", suffix=".partial")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staging, folder / name)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(staging)
        raise
    return folder / name


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def copy_files(source: Path, destination: Path, names: tuple[str, ...]) -> None:
    """Copy a fixed list of regular files, never links or folders, writing the last one last."""
    destination.mkdir(parents=True, exist_ok=True)
    for name in names:
        limit = MAX_MODEL_BYTES if name == MODEL_NAME else MAX_JSON_BYTES
        write_atomic(destination, name, read_bytes(Path(source) / name, limit=limit))


def score_kind(model: str) -> str:
    return "reconstruction_error" if model == UNSUPERVISED_MODEL else "logit"


def _score_function(model: nn.Module, kind: str) -> Callable[[np.ndarray], np.ndarray]:
    if kind == "reconstruction_error":
        return lambda features: predict_anomaly_scores(model, features)
    return lambda features: predict_logits(model, features)


def scoring_model(
    model: nn.Module,
    spec: RunSpec,
    model_version: str,
    transform: FeatureTransform,
    threshold: float = 0.0,
) -> ScoringModel:
    """The checkpoint as `scoring.ScoringModel`, so validation, test and the endpoint score alike.

    Validation scoring doesn't use the threshold; only the frozen bundle sets the real one.
    """
    kind = score_kind(spec.model)
    return ScoringModel(model_version, kind, threshold, transform, _score_function(model, kind))


def _skeleton(spec: RunSpec, n_features: int) -> nn.Module:
    """An untrained model of the spec's architecture, to load saved weights into."""
    with torch.random.fork_rng(devices=[]):
        if spec.model == UNSUPERVISED_MODEL:
            return build_autoencoder(n_features, dropout=spec.dropout, seed=spec.seed)
        if spec.model == "encoder_classifier":
            encoder = build_autoencoder(n_features, dropout=spec.dropout, seed=spec.seed).encoder
            return EncoderClassifier(encoder, n_features, spec.dropout)
        return build_model(spec.model, n_features, dropout=spec.dropout, seed=spec.seed)


@dataclass(frozen=True, eq=False)
class LoadedRun:
    """A checked run folder: its model in eval mode, its transform and its record."""

    spec: RunSpec
    model: nn.Module
    transform: FeatureTransform
    model_version: str
    model_sha256: str
    stopped_for_time: bool
    diverged: bool
    mlflow_run_id: str
    record: Mapping[str, Any]

    @property
    def score_kind(self) -> str:
        return score_kind(self.spec.model)

    def scoring_model(self, threshold: float = 0.0) -> ScoringModel:
        return scoring_model(self.model, self.spec, self.model_version, self.transform, threshold)


def _is_count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _check_training(spec: RunSpec, training: dict[str, Any]) -> None:
    counts = ["epochs", "best_epoch"]
    if spec.model == UNSUPERVISED_MODEL:
        counts += ["legitimate_rows", "excluded_fraud_rows"]
    precision = training.get("best_validation_average_precision")
    if (
        not all(_is_count(training.get(name)) for name in counts)
        or not all(isinstance(training.get(name), bool) for name in _FLAGS)
        or isinstance(precision, bool)
        or not isinstance(precision, int | float)
        or not 0 <= precision <= 1
        or sum(training[name] for name in _FLAGS) > 1
        # A diverged run kept a finished epoch and dropped the one that diverged. Only a
        # classifier's training ends that way; the autoencoder's never records it.
        or (
            training["diverged"]
            and (
                spec.model == UNSUPERVISED_MODEL
                or not 1 <= training["best_epoch"] <= training["epochs"] < training["max_epochs"]
            )
        )
    ):
        raise RunRefused(f"{spec.run_id}: {RUN_NAME}'s training section is not valid")


def _check_record(
    record: object, spec: RunSpec, lineage: Lineage, transform_id: str
) -> dict[str, Any]:
    name, version = COMPONENTS["train"]
    if not isinstance(record, dict) or record.get("format") != RUN_FORMAT:
        raise RunRefused(f"{spec.run_id}: {RUN_NAME} is not a run record of {RUN_FORMAT}")
    if record.get("spec") != spec.to_json():
        raise RunRefused(f"{spec.run_id}: the run was not trained with the plan's settings")
    if record.get("component") != {"name": name, "version": version}:
        raise RunRefused(f"{spec.run_id}: the run was not trained by {name} version {version}")
    if record.get("lineage") != lineage.to_json():
        raise RunRefused(
            f"{spec.run_id}: the run's lineage (commit, environment, data or split) differs"
        )
    if record.get("transform_id") != transform_id:
        raise RunRefused(f"{spec.run_id}: the run's feature transform is not the expected one")
    model, training = record.get("model"), record.get("training")
    if not isinstance(model, dict) or not isinstance(training, dict):
        raise RunRefused(f"{spec.run_id}: {RUN_NAME} has no model or training section")
    sha256, size = model.get("sha256"), model.get("size_bytes")
    if (
        not isinstance(sha256, str)
        or not _HEX64.fullmatch(sha256)
        or isinstance(size, bool)
        or not isinstance(size, int)
        or not 0 < size <= MAX_MODEL_BYTES
        or model.get("version") != f"{spec.run_id}-{sha256[:12]}"
        or model.get("score_kind") != score_kind(spec.model)
    ):
        raise RunRefused(f"{spec.run_id}: {RUN_NAME}'s model section is not valid")
    if training.get("max_epochs") != EPOCHS:
        raise RunRefused(f"{spec.run_id}: the run was not planned with {EPOCHS} epochs")
    _check_training(spec, training)
    mlflow_run_id = record.get("mlflow_run_id")
    if not isinstance(mlflow_run_id, str) or not _MLFLOW_RUN_ID.fullmatch(mlflow_run_id):
        raise RunRefused(f"{spec.run_id}: {RUN_NAME} has no valid MLflow run ID")
    return record


def load_run(
    folder: Path,
    spec: RunSpec,
    lineage: Lineage,
    *,
    transform_id: str,
    model_sha256: str | None = None,
) -> LoadedRun:
    """Load and check the run folder of spec, trained with lineage and transform transform_id.

    model_sha256, when given, is the checkpoint's digest from a record outside the folder, for
    example a registered model's tag; a folder with another checkpoint is refused before PyTorch
    reads it.
    """
    folder = Path(folder)
    if not os.path.lexists(folder / RUN_NAME):
        raise RunRefused(f"{spec.run_id}: the folder has no {RUN_NAME}, so its job did not finish")
    record = _check_record(read_json(folder / RUN_NAME), spec, lineage, transform_id)
    sha256, size = record["model"]["sha256"], record["model"]["size_bytes"]
    if model_sha256 is not None and sha256 != model_sha256:
        raise RunRefused(f"{spec.run_id}: {MODEL_NAME} is not the expected checkpoint")
    try:
        weights = _read_bounded(folder / MODEL_NAME, limit=MAX_MODEL_BYTES, size=size)
    except SplitRefused as error:
        raise RunRefused(f"{spec.run_id}: {error}") from None
    if hashlib.sha256(weights).hexdigest() != sha256:
        raise RunRefused(f"{spec.run_id}: {MODEL_NAME} does not have the recorded SHA-256")
    try:
        transform = load_transform(folder, expected_id=transform_id)
    except ValueError as error:
        raise RunRefused(f"{spec.run_id}: {error}") from None
    try:
        state = torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True)
        model = _skeleton(spec, transform.n_features)
        model.load_state_dict(state, strict=True)
    except Exception as error:
        raise RunRefused(
            f"{spec.run_id}: {MODEL_NAME} does not hold this model's weights"
            f" ({type(error).__name__})"
        ) from None
    model.eval()
    return LoadedRun(
        spec=spec,
        model=model,
        transform=transform,
        model_version=record["model"]["version"],
        model_sha256=sha256,
        stopped_for_time=record["training"]["stopped_for_time"],
        diverged=record["training"]["diverged"],
        mlflow_run_id=record["mlflow_run_id"],
        record=record,
    )


def use_job_threads() -> None:
    """Use one thread per core of the D8s_v3 node, as every job does."""
    torch.set_num_threads(THREADS)


def _pretrained(
    folder: Path | None, choices: Choices | None, lineage: Lineage, transform: FeatureTransform
) -> PretrainingResult:
    if folder is None:
        raise RunRefused(f"an encoder classifier needs {PRETRAINED_RUN}'s run folder")
    loaded = load_run(
        folder, resolve(PRETRAINED_RUN, choices), lineage, transform_id=transform.transform_id
    )
    if loaded.stopped_for_time:
        raise RunRefused(
            f"{PRETRAINED_RUN} stopped for time, so the encoder classifier has no complete"
            " pretrained encoder; limits are exhausted, ask the owner"
        )
    training = loaded.record["training"]
    return PretrainingResult(
        model=loaded.model,
        best_epoch=training["best_epoch"],
        best_validation_average_precision=training["best_validation_average_precision"],
        history=(),
        stopped_early=training["stopped_early"],
        legitimate_rows=training["legitimate_rows"],
        excluded_fraud_rows=training["excluded_fraud_rows"],
    )


def _train(
    spec: RunSpec,
    data: TrainingPartitions,
    transform: FeatureTransform,
    pretrained: PretrainingResult | None,
    budget: float,
    clock: Callable[[], float],
) -> tuple[nn.Module, dict[str, Any]]:
    # Validation rows the scoring contract refuses never reach the model; each epoch's AP counts
    # them flagged, as score_validation does after training (#128).
    _, scored, validation_x = screen_rows(transform, data.validation.features)
    labels = data.validation.labels
    refused_labels = np.delete(labels, scored)
    arrays = (transform.apply(data.train.features), data.train.labels, validation_x, labels[scored])
    if spec.model == UNSUPERVISED_MODEL:
        autoencoder = build_autoencoder(transform.n_features, dropout=spec.dropout, seed=spec.seed)
        config = PretrainingConfig(
            seed=spec.seed, learning_rate=spec.learning_rate, max_epochs=EPOCHS
        )
        result = pretrain_autoencoder(
            autoencoder,
            config,
            *arrays,
            time_budget_seconds=budget,
            clock=clock,
            refused_validation_labels=refused_labels,
        )
        # Pretraining raises on a value that is not finite instead of keeping an earlier epoch.
        diverged = False
        extra = {
            "legitimate_rows": result.legitimate_rows,
            "excluded_fraud_rows": result.excluded_fraud_rows,
        }
    else:
        if pretrained is not None:
            model = build_encoder_classifier(pretrained, dropout=spec.dropout, seed=spec.seed)
        else:
            model = build_model(
                spec.model, transform.n_features, dropout=spec.dropout, seed=spec.seed
            )
        config = TrainingConfig(
            imbalance=spec.imbalance,
            seed=spec.seed,
            learning_rate=spec.learning_rate,
            max_epochs=EPOCHS,
        )
        result = train_model(
            model,
            config,
            *arrays,
            time_budget_seconds=budget,
            clock=clock,
            refused_validation_labels=refused_labels,
        )
        diverged = result.diverged
        extra = {}
    return result.model, {
        "max_epochs": EPOCHS,
        "epochs": len(result.history),
        "best_epoch": result.best_epoch,
        "best_validation_average_precision": result.best_validation_average_precision,
        "stopped_early": result.stopped_early,
        "stopped_for_time": result.stopped_for_time,
        "diverged": diverged,
        **extra,
    }


def validation_summary(result: RunResult) -> dict[str, Any]:
    evaluation = result.evaluation
    return {
        "threshold": result.threshold_choice.threshold,
        "true_positives": evaluation.true_positives,
        "false_positives": evaluation.false_positives,
        "average_precision": evaluation.average_precision,
        "refused_rows": result.refusals.rows,
        "scoring_seconds": result.scoring_seconds,
    }


def train_run(
    run_id: str,
    *,
    choices: Choices | None,
    lineage: Lineage,
    manifest_folder: Path,
    train_folder: Path,
    validation_folder: Path,
    pretrained_folder: Path | None,
    out_folder: Path,
    payloads: Payloads,
    started: float,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Train run_id and write its run folder to out_folder; return its `run.json` record.

    started is the job's start on clock. Training stops at an epoch boundary before
    `MAX_RUN_MINUTES - RESERVE_MINUTES` minutes from then, keeps its best epoch, and records
    `stopped_for_time`; the next selection step then stops the workflow. A classifier whose training
    diverges keeps its best finished epoch and records `diverged`, and selection ranks it with a
    warning; one that diverges before any epoch finished raises `TrainingDiverged` and writes no
    `run.json`.
    """
    spec = resolve(run_id, choices)
    out_folder = Path(out_folder)
    inputs = [Path(manifest_folder), Path(train_folder), Path(validation_folder)]
    if pretrained_folder is not None:
        inputs.append(Path(pretrained_folder))
    if folders_overlap([*inputs, out_folder]):
        raise RunRefused("the output folder must be apart from every input folder")
    if os.path.lexists(out_folder / RUN_NAME):
        raise RunRefused(f"the output folder already holds a {RUN_NAME}")
    out_folder.mkdir(parents=True, exist_ok=True)
    data = read_partitions(
        lineage,
        manifest_folder=manifest_folder,
        train_folder=train_folder,
        validation_folder=validation_folder,
    )
    transform = fit_feature_transform(spec.feature_set, data.train)
    pretrained = None
    if spec.needs_pretrained:
        pretrained = _pretrained(pretrained_folder, choices, lineage, transform)
    budget = started + (MAX_RUN_MINUTES - RESERVE_MINUTES) * 60 - clock()
    if budget <= 0:
        raise RunRefused(f"{run_id}: no training time is left before the 50-minute mark")
    train_started = clock()
    model, training = _train(spec, data, transform, pretrained, budget, clock)
    training["seconds"] = clock() - train_started

    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    weights = buffer.getvalue()
    sha256 = hashlib.sha256(weights).hexdigest()
    model_version = f"{run_id}-{sha256[:12]}"
    write_atomic(out_folder, MODEL_NAME, weights)
    save_transform(transform, out_folder)

    result = score_validation(
        approach=run_id,
        seed=spec.seed,
        scorer=scoring_model(model, spec, model_version, transform).scorer(),
        features=data.validation.features,
        feature_row_ids=data.validation.row_ids,
        rows=data.validation.rows_record(),
        params=spec.params(),
        versions=lineage.versions(transform.transform_id),
    )
    with payloads.open(run_id) as tracker:
        log_validation_run(tracker, result)
        mlflow_run_id = tracker.run_id
    name, version = COMPONENTS["train"]
    record = {
        "format": RUN_FORMAT,
        "run_id": run_id,
        "spec": spec.to_json(),
        "component": {"name": name, "version": version},
        "lineage": lineage.to_json(),
        "transform_id": transform.transform_id,
        "model": {
            "sha256": sha256,
            "size_bytes": len(weights),
            "version": model_version,
            "score_kind": score_kind(spec.model),
        },
        "pretrained": None if pretrained is None else PRETRAINED_RUN,
        "training": training,
        "validation": validation_summary(result),
        "mlflow_run_id": mlflow_run_id,
    }
    write_atomic(out_folder, RUN_NAME, json_bytes(record))
    return record
