"""The one evaluation of the frozen winner on the test partition (#25, decision #11).

The evaluation job:

1. reads `frozen.json` and rebuilds the ranking from its six repeat runs on validation
   (`select.check_frozen`), so it tests exactly the checkpoint and threshold selection froze;
2. claims the test partition: it creates `claim.json` in the claims folder, a fixed folder per
   split ID, before `test.csv` is opened;
3. scores the winner once on test, makes a replay plan for the endpoint (#69), and writes
   `result.json` last, holding the report as the MLflow calls that log it;
4. publishes the bundle (the winner's run files, `frozen.json` and `test_report.json`) and the
   replay plan, logs the report to MLflow, and writes `evaluation.json` last, naming the MLflow
   run that holds the finished report in `mlflow_run_id`.

A retry finds the claim and its result, and publishes and logs them again without reading test.
For example, if the job is cancelled while logging to MLflow, the retry gives the same report and
never opens `test.csv`. A claim without a result means an earlier job may have read the test rows,
so the job refuses and the owner decides what happens next.

The evaluation job itself never runs twice, so a job that stored its result and then failed, for
example because MLflow was unavailable for a moment, is recovered by the publication job (#78).
It runs `publish_stored`, which takes no test folder at all: it never creates the claims folder or
a claim, and publishes only a claim and result that are already stored.
"""

import contextlib
import hashlib
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fraud_detection.features import TransformRefused
from fraud_detection.pipelines.plan import PlanRefused, resolve
from fraud_detection.pipelines.runs import (
    RUN_FILES,
    Lineage,
    RunRefused,
    copy_files,
    json_bytes,
    load_run,
    read_bytes,
    read_json,
    write_atomic,
)
from fraud_detection.pipelines.select import (
    FROZEN_NAME,
    FrozenWinner,
    SelectionRefused,
    check_frozen,
    read_frozen,
)
from fraud_detection.pipelines.tracking import Payloads, RecordingTracker, replay
from fraud_detection.reporting import log_test_result
from fraud_detection.scoring import (
    MAX_PLAN_BYTES,
    PLAN_NAME,
    ReplayPlan,
    ReplayRefused,
    ScoringModel,
    evaluate_with_reference,
    replay_plan,
)
from fraud_detection.splitting.partitions import (
    SplitManifest,
    load_manifest,
    read_training_partitions,
)
from fraud_detection.splitting.split import folders_overlap

CLAIM_FORMAT = "fraud-test-claim/1"
RESULT_FORMAT = "fraud-test-result/1"
EVALUATION_FORMAT = "fraud-evaluation/2"
CLAIM_NAME = "claim.json"
RESULT_NAME = "result.json"
REPORT_NAME = "test_report.json"
EVALUATION_NAME = "evaluation.json"
BUNDLE_FOLDER = "bundle"
# The files of a bundle, and the only ones a registered model holds.
BUNDLE_FILES = (*RUN_FILES, FROZEN_NAME)
REPLAY_FOLDER = "replay"
# The test report holds the precision-recall curve, with up to one point per test row.
MAX_RESULT_BYTES = 1 << 26
# The registered model's tags that `load_scoring_model` checks; together they name every file of
# the bundle.
LINEAGE_TAGS = ("code_commit", "environment_sha256", "data_sha256", "split_id")
WINNER_TAGS = (
    "fingerprint",
    "run_id",
    "model_version",
    "model_sha256",
    "transform_id",
    "score_kind",
    "threshold",
)
MODEL_TAGS = (*LINEAGE_TAGS, *WINNER_TAGS)
_HEX64 = re.compile(r"[0-9a-f]{64}")


class EvaluationRefused(Exception):
    """The evaluation could not run as asked; the test rows were not read. Safe to show."""


def fingerprint(frozen: dict[str, Any]) -> str:
    """The SHA-256 of a checked `frozen.json`'s content: the one winner a claim is for."""
    return hashlib.sha256(json_bytes(frozen)).hexdigest()


@dataclass(frozen=True)
class Evaluated:
    """What the evaluation published, and whether it came from an earlier job's result."""

    fingerprint: str
    model_version: str
    model_sha256: str
    transform_id: str
    threshold: float
    report: dict[str, Any]
    replay_plan_id: str | None
    reused: bool
    mlflow_run_id: str


def evaluate_frozen(
    frozen_folder: Path,
    *,
    lineage: Lineage,
    manifest_folder: Path,
    train_folder: Path,
    validation_folder: Path,
    test_folder: Path,
    claims_folder: Path,
    out_folder: Path,
    payloads: Payloads,
) -> Evaluated:
    """Test the frozen winner once per split, or publish the result of the job that did."""
    return _evaluate(
        frozen_folder,
        lineage=lineage,
        manifest_folder=manifest_folder,
        train_folder=train_folder,
        validation_folder=validation_folder,
        test_folder=Path(test_folder),
        claims_folder=claims_folder,
        out_folder=out_folder,
        payloads=payloads,
    )


def publish_stored(
    frozen_folder: Path,
    *,
    lineage: Lineage,
    manifest_folder: Path,
    train_folder: Path,
    validation_folder: Path,
    claims_folder: Path,
    out_folder: Path,
    payloads: Payloads,
) -> Evaluated:
    """Publish the result an earlier job stored for this winner, with no test folder (#78).

    It checks and publishes exactly as `evaluate_frozen` does when it finds a stored result, and
    refuses when no job claimed the test partition, or a claim has no result.
    """
    return _evaluate(
        frozen_folder,
        lineage=lineage,
        manifest_folder=manifest_folder,
        train_folder=train_folder,
        validation_folder=validation_folder,
        test_folder=None,
        claims_folder=claims_folder,
        out_folder=out_folder,
        payloads=payloads,
    )


def _evaluate(
    frozen_folder: Path,
    *,
    lineage: Lineage,
    manifest_folder: Path,
    train_folder: Path,
    validation_folder: Path,
    test_folder: Path | None,
    claims_folder: Path,
    out_folder: Path,
    payloads: Payloads,
) -> Evaluated:
    """Test or reuse the stored result, publish it, log it, then write `evaluation.json`.

    With test_folder None, only a stored result can be published, and the claims folder is
    only read.
    """
    frozen_folder, claims_folder, out_folder = (
        Path(frozen_folder),
        Path(claims_folder),
        Path(out_folder),
    )
    inputs = [Path(folder) for folder in (frozen_folder, manifest_folder, train_folder)]
    inputs += [Path(validation_folder), *([] if test_folder is None else [test_folder])]
    if folders_overlap([*inputs, claims_folder, out_folder]):
        raise EvaluationRefused("every input, the claims folder and the output must be apart")
    if os.path.lexists(out_folder / EVALUATION_NAME) or os.path.lexists(out_folder / BUNDLE_FOLDER):
        raise EvaluationRefused("the output folder already holds an evaluation")
    manifest = load_manifest(Path(manifest_folder), split_id=lineage.split_id)
    data = read_training_partitions(
        manifest, train_folder=Path(train_folder), validation_folder=Path(validation_folder)
    )
    try:
        frozen = check_frozen(frozen_folder, lineage, data)
    except SelectionRefused as error:
        raise EvaluationRefused(str(error)) from None
    model = frozen.run.scoring_model(frozen.record["winner"]["threshold"])
    _preflight(frozen, model, manifest)
    claimed = fingerprint(dict(frozen.record))
    if test_folder is None:
        result = _stored_result(claims_folder, claimed)
        if result is None:
            raise EvaluationRefused(
                "no job claimed the test partition, so there is no stored result to publish;"
                " the owner decides"
            )
        reused = True
    else:
        claims_folder.mkdir(parents=True, exist_ok=True)
        result = _stored_result(claims_folder, claimed)
        reused = result is not None
        if result is None:
            _claim(claims_folder, claimed, frozen)
            result = _test(claims_folder, claimed, frozen, model, manifest, test_folder)
    report, plan = _checked(claims_folder, result)
    _publish(out_folder, frozen, report, plan)
    record = _evaluation_record(claimed, frozen, model, plan, reused)
    load_scoring_model(out_folder / BUNDLE_FOLDER, scoring_tags(record))
    with payloads.open(f"test-{lineage.split_id[:12]}") as tracker:
        replay(result["calls"], tracker)
        mlflow_run_id = tracker.run_id
    # Recorded once the run has ended FINISHED, so it names the finished report, not a failed try.
    record["mlflow_run_id"] = mlflow_run_id
    write_atomic(out_folder, EVALUATION_NAME, json_bytes(record))
    if plan is None:
        raise EvaluationRefused(
            f"the test report is published in MLflow run {mlflow_run_id}, but the endpoint has no"
            f" replay plan: {result['replay_refused']}"
        )
    return Evaluated(
        fingerprint=claimed,
        model_version=model.model_version,
        model_sha256=frozen.run.model_sha256,
        transform_id=model.transform.transform_id,
        threshold=model.threshold,
        report=report,
        replay_plan_id=plan.plan_id,
        reused=reused,
        mlflow_run_id=mlflow_run_id,
    )


def _preflight(frozen: FrozenWinner, model: ScoringModel, manifest: SplitManifest) -> None:
    """The checks the test step makes before it reads test, made before the claim instead."""
    median = frozen.ranking.winner.median_run
    if (
        model.transform.split_id != manifest.split_id
        or median.validation_rows.sha256 != manifest.entries["validation"].records_sha256
        or (model.model_version, model.score_kind) != (median.model_version, median.score_kind)
        or model.threshold != median.threshold_choice.threshold
    ):
        raise EvaluationRefused("the frozen winner does not belong to this split")


def _stored_result(claims_folder: Path, claimed: str) -> dict[str, Any] | None:
    """The result of the job that claimed this winner's test, or None if no job claimed it."""
    has_claim = os.path.lexists(claims_folder / CLAIM_NAME)
    has_result = os.path.lexists(claims_folder / RESULT_NAME)
    if not has_claim and not has_result:
        return None
    if not has_claim:
        raise EvaluationRefused(f"the claims folder holds {RESULT_NAME} without {CLAIM_NAME}")
    claim = _read(claims_folder / CLAIM_NAME)
    if not isinstance(claim, dict) or claim.get("fingerprint") != claimed:
        raise EvaluationRefused(
            "the test partition was claimed for another frozen winner; the owner decides"
        )
    if not has_result:
        raise EvaluationRefused(
            "the test partition was claimed, but no result was written, so an earlier job may"
            " have read the test rows; the owner decides"
        )
    return _check_result(_read(claims_folder / RESULT_NAME, limit=MAX_RESULT_BYTES), claimed)


def _claim(claims_folder: Path, claimed: str, frozen: FrozenWinner) -> None:
    """Create `claim.json`, synced, and check it is this job's before test is opened."""
    claim = {
        "format": CLAIM_FORMAT,
        "fingerprint": claimed,
        "split_id": frozen.record["lineage"]["split_id"],
        "winner": frozen.record["winner"],
    }
    data = json_bytes(claim)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(claims_folder / CLAIM_NAME, flags, 0o644)
    except FileExistsError:
        raise EvaluationRefused("another job claimed the test partition first") from None
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    _sync_folder(claims_folder)
    if _read(claims_folder / CLAIM_NAME) != claim:
        raise EvaluationRefused(f"{CLAIM_NAME} changed after this job wrote it")


def _sync_folder(folder: Path) -> None:
    # Makes the new name durable where the file system supports it; a mounted blob may not.
    with contextlib.suppress(OSError):
        descriptor = os.open(folder, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def _test(
    claims_folder: Path,
    claimed: str,
    frozen: FrozenWinner,
    model: ScoringModel,
    manifest: SplitManifest,
    test_folder: Path,
) -> dict[str, Any]:
    """Score the winner on test once, and write the replay plan and then `result.json`."""
    reference = evaluate_with_reference(manifest, test_folder, ranking=frozen.ranking, model=model)
    tracker = RecordingTracker()
    log_test_result(tracker, reference.evaluation.result)
    try:
        plan: ReplayPlan | None = replay_plan(reference)
        refused = None
    except ReplayRefused as error:
        plan, refused = None, str(error)
    if plan is not None:
        write_atomic(claims_folder, PLAN_NAME, plan.to_json().encode("utf-8"))
    result = {
        "format": RESULT_FORMAT,
        "fingerprint": claimed,
        "calls": tracker.calls,
        "replay_plan_id": plan.plan_id if plan else None,
        "replay_refused": refused,
    }
    write_atomic(claims_folder, RESULT_NAME, json_bytes(result))
    return _check_result(_read(claims_folder / RESULT_NAME, limit=MAX_RESULT_BYTES), claimed)


def _check_result(result: object, claimed: str) -> dict[str, Any]:
    keys = {"format", "fingerprint", "calls", "replay_plan_id", "replay_refused"}
    if not isinstance(result, dict) or set(result) != keys or result["format"] != RESULT_FORMAT:
        raise EvaluationRefused(f"{RESULT_NAME}: not a result of {RESULT_FORMAT}")
    if result["fingerprint"] != claimed:
        raise EvaluationRefused(f"{RESULT_NAME}: it is the result for another frozen winner")
    plan_id, refused = result["replay_plan_id"], result["replay_refused"]
    if not (
        (isinstance(plan_id, str) and _HEX64.fullmatch(plan_id) and refused is None)
        or (plan_id is None and isinstance(refused, str) and refused)
    ):
        raise EvaluationRefused(f"{RESULT_NAME}: needs a replay plan ID or why there is none")
    return result


def _checked(
    claims_folder: Path, result: dict[str, Any]
) -> tuple[dict[str, Any], ReplayPlan | None]:
    """The test report in result's calls, and the replay plan it names."""
    reports = [
        call[1]
        for call in result["calls"]
        if isinstance(call, list)
        and len(call) == 3
        and call[0] == "log_dict"
        and call[2] == REPORT_NAME
    ]
    if len(reports) != 1 or not isinstance(reports[0], dict):
        raise EvaluationRefused(f"{RESULT_NAME}: it needs exactly one {REPORT_NAME}")
    plan = None
    if result["replay_plan_id"] is not None:
        try:
            text = read_bytes(claims_folder / PLAN_NAME, limit=MAX_PLAN_BYTES)
            plan = ReplayPlan.from_json(text, expected_id=result["replay_plan_id"])
        except (RunRefused, ReplayRefused) as error:
            raise EvaluationRefused(str(error)) from None
    return reports[0], plan


def _publish(
    out_folder: Path, frozen: FrozenWinner, report: dict[str, Any], plan: ReplayPlan | None
) -> None:
    """Write the bundle, with the test report last, and the replay plan beside it."""
    bundle = out_folder / BUNDLE_FOLDER
    try:
        copy_files(frozen.folder, bundle, RUN_FILES)
    except RunRefused as error:
        raise EvaluationRefused(str(error)) from None
    write_atomic(bundle, FROZEN_NAME, json_bytes(dict(frozen.record)))
    write_atomic(bundle, REPORT_NAME, json_bytes(report))
    if plan is not None:
        (out_folder / REPLAY_FOLDER).mkdir(parents=True, exist_ok=True)
        write_atomic(out_folder / REPLAY_FOLDER, PLAN_NAME, plan.to_json().encode("utf-8"))


def _evaluation_record(
    claimed: str,
    frozen: FrozenWinner,
    model: ScoringModel,
    plan: ReplayPlan | None,
    reused: bool,
) -> dict[str, Any]:
    """`evaluation.json` without its `mlflow_run_id`, known only once the report is logged."""
    winner = frozen.record["winner"]
    return {
        "format": EVALUATION_FORMAT,
        "fingerprint": claimed,
        "lineage": frozen.record["lineage"],
        "run_id": winner["run_id"],
        "approach": winner["approach"],
        "model_version": model.model_version,
        "model_sha256": frozen.run.model_sha256,
        "transform_id": model.transform.transform_id,
        "score_kind": winner["score_kind"],
        "threshold": model.threshold,
        "replay_plan_id": plan.plan_id if plan else None,
        "reused": reused,
    }


def scoring_tags(record: Mapping[str, Any]) -> dict[str, str]:
    """The tags `load_scoring_model` checks, from an `evaluation.json` record.

    For example `"threshold": "0.8125"`: every value is a string, as registered model tags are.
    """
    return {
        **{key: str(record["lineage"][key]) for key in LINEAGE_TAGS},
        **{key: str(record[key]) for key in WINNER_TAGS if key != "threshold"},
        "threshold": repr(record["threshold"]),
    }


def load_scoring_model(bundle_folder: Path, tags: Mapping[str, str]) -> ScoringModel:
    """The frozen winner in a published bundle, as the endpoint serves it (#69).

    tags are the registered model's tags (see `MODEL_TAGS`). They come from outside the bundle and
    name every file in it: the lineage and `fingerprint` name `frozen.json`, with the winner's
    threshold; `model_sha256` names the checkpoint, and is checked before PyTorch reads it; and
    `transform_id` the feature transform. So a bundle with any file changed is refused, for example
    a threshold edited after the test.
    """
    bundle_folder = Path(bundle_folder)
    try:
        expected = {key: tags[key] for key in MODEL_TAGS}
        lineage = Lineage(**{key: expected[key] for key in LINEAGE_TAGS})
        selection, record = read_frozen(bundle_folder, lineage)
        winner = record["winner"]
        run = load_run(
            bundle_folder,
            resolve(winner["run_id"], selection.choices),
            lineage,
            transform_id=expected["transform_id"],
            model_sha256=expected["model_sha256"],
        )
        found = {
            **lineage.to_json(),
            "fingerprint": fingerprint(record),
            "run_id": winner["run_id"],
            "model_version": run.model_version,
            "model_sha256": run.model_sha256,
            "transform_id": run.transform.transform_id,
            "score_kind": run.score_kind,
            "threshold": repr(winner["threshold"]),
        }
    except (TypeError, KeyError, RunRefused, SelectionRefused, PlanRefused, TransformRefused):
        raise EvaluationRefused("the bundle is not a valid frozen winner") from None
    if (winner["model_version"], winner["score_kind"]) != (run.model_version, run.score_kind):
        raise EvaluationRefused("the bundle's checkpoint is not the frozen winner's")
    differ = sorted(key for key in MODEL_TAGS if found[key] != expected[key])
    if differ:
        raise EvaluationRefused(f"the bundle differs from its tags: {', '.join(differ)}")
    return run.scoring_model(winner["threshold"])


def _read(path: Path, *, limit: int | None = None) -> Any:
    try:
        return read_json(path) if limit is None else read_json(path, limit=limit)
    except RunRefused as error:
        raise EvaluationRefused(str(error)) from None
