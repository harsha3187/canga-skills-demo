"""One MLflow run per payload, ended FAILED unless its report completed (#46).

`reporting.py`'s functions log a seed run, a finalist or a test result into the run the caller has
open, and set the tag `report_complete=true` last. `payload_run` opens that run, nested under the
job's run, and ends it FINISHED only when the tag was set. For example, if `log_finalist` raises
halfway, the finalist's run ends FAILED and the job fails.

MLflow is not a project dependency (D-21): only the job environment installs it. `load_mlflow()`
imports it inside a job, and tests pass a fake module or skip.
"""

import contextlib
import importlib
import os
import re
from collections.abc import Iterable, Iterator, Mapping
from contextlib import AbstractContextManager
from typing import Any, Protocol

TELEMETRY_OFF = {"MLFLOW_DISABLE_TELEMETRY": "true", "DO_NOT_TRACK": "true"}
ASYNC_LOGGING = "MLFLOW_ENABLE_ASYNC_LOGGING"
# What every job node sets, so the tag `report_complete` proves the report is whole.
JOB_ENVIRONMENT = {**TELEMETRY_OFF, ASYNC_LOGGING: "false"}
_NAME = re.compile(r"[A-Za-z0-9_.-]{1,100}")
_RUN_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


class TrackingRefused(RuntimeError):
    """MLflow is set up in a way that would make a report unreliable, or a report was cut short."""


def load_mlflow() -> Any:
    """Import MLflow for a job, with telemetry off, or refuse while async logging is on."""
    if os.environ.get(ASYNC_LOGGING, "false").strip().lower() not in ("", "false", "0"):
        raise TrackingRefused(
            f"{ASYNC_LOGGING} must stay off: with async logging a failed write can land after the"
            " report_complete tag"
        )
    # MLflow reads these when it starts, so set them before the import.
    os.environ.update(TELEMETRY_OFF)
    return importlib.import_module("mlflow")


class Tracker(Protocol):
    run_id: str

    def log_params(self, params: dict[str, Any]) -> None: ...

    def log_metrics(self, metrics: dict[str, float]) -> None: ...

    def set_tags(self, tags: dict[str, Any]) -> None: ...

    def log_dict(self, dictionary: dict[str, Any], artifact_file: str) -> None: ...


class Payloads(Protocol):
    """Opens one tracked run per payload. Each yields a `reporting.Tracker` with its run ID."""

    def open(self, name: str) -> AbstractContextManager[Tracker]: ...


class PayloadRun:
    """The `reporting.Tracker` of one MLflow run. It notices the tag `report_complete=true`.

    Every call checks that its run is still MLflow's active run, so a report can't land in a
    nested run by mistake.
    """

    def __init__(self, mlflow: Any, run_id: str, reserved: Iterable[str] = ()) -> None:
        self._mlflow = mlflow
        self.run_id = run_id
        self.complete = False
        self._reserved = frozenset(reserved)

    def _check_active(self) -> None:
        active = self._mlflow.active_run()
        if active is None or active.info.run_id != self.run_id:
            raise TrackingRefused("a report must be logged into its own run while it is active")

    def log_params(self, params: dict[str, Any]) -> None:
        self._check_active()
        self._mlflow.log_params(params)

    def log_metrics(self, metrics: dict[str, float]) -> None:
        self._check_active()
        self._mlflow.log_metrics(metrics)

    def set_tags(self, tags: dict[str, Any]) -> None:
        self._check_active()
        if self._reserved.intersection(tags):
            raise TrackingRefused("a report can't change its run's lineage tags")
        self._mlflow.set_tags(tags)
        if tags.get("report_complete") == "true":
            self.complete = True

    def log_dict(self, dictionary: dict[str, Any], artifact_file: str) -> None:
        self._check_active()
        self._mlflow.log_dict(dictionary, artifact_file)


@contextlib.contextmanager
def payload_run(
    mlflow: Any, name: str, *, tags: Mapping[str, str] | None = None
) -> Iterator[PayloadRun]:
    """Open one run, nested if a run is active; end it FINISHED only if its report completed.

    tags, for example the job's lineage, are set on the run before the report is logged, and the
    report can't set them again.
    """
    if not isinstance(name, str) or _NAME.fullmatch(name) is None:
        raise ValueError("a payload run's name must be 1 to 100 letters, digits, '_', '.' or '-'")
    nested = mlflow.active_run() is not None
    active = mlflow.start_run(run_name=name, nested=nested)
    run_id = str(active.info.run_id)
    if _RUN_ID.fullmatch(run_id) is None:
        mlflow.end_run(status="FAILED")
        raise TrackingRefused("MLflow returned a run ID of an unexpected form")
    run = PayloadRun(mlflow, run_id, reserved=tags or ())
    try:
        if tags:
            mlflow.set_tags(dict(tags))
        yield run
    except BaseException:
        mlflow.end_run(status="FAILED")
        raise
    if not run.complete:
        mlflow.end_run(status="FAILED")
        raise TrackingRefused(f"{name}: the report did not complete, so its run ended FAILED")
    mlflow.end_run(status="FINISHED")


class MlflowPayloads:
    """`Payloads` over the mlflow module, inside the job's own run, each tagged with tags."""

    def __init__(self, mlflow: Any, tags: Mapping[str, str]) -> None:
        self._mlflow = mlflow
        self._tags = dict(tags)

    def open(self, name: str) -> AbstractContextManager[PayloadRun]:
        return payload_run(self._mlflow, name, tags=self._tags)


@contextlib.contextmanager
def job_run(mlflow: Any, tags: Mapping[str, str]) -> Iterator[MlflowPayloads]:
    """Open the job's run, tagged with tags, so each payload's run is its child with those tags.

    tags are the job's lineage, for example `{"code_commit": "3f2a…", "split_id": "9c41…", …}`.
    In an Azure ML job, `start_run()` attaches to the job's own run, which Azure ML names in
    `MLFLOW_RUN_ID`; elsewhere it starts a new one.
    """
    with mlflow.start_run():
        mlflow.set_tags(dict(tags))
        yield MlflowPayloads(mlflow, tags)


class RecordingTracker:
    """A `reporting.Tracker` that keeps every call, to write them down and replay them later.

    The evaluation job records `log_test_result` this way, so a retry logs the same report from
    the stored result without reading the test rows again.
    """

    def __init__(self) -> None:
        self.calls: list[list[Any]] = []

    def log_params(self, params: dict[str, Any]) -> None:
        self.calls.append(["log_params", dict(params)])

    def log_metrics(self, metrics: dict[str, float]) -> None:
        self.calls.append(["log_metrics", dict(metrics)])

    def set_tags(self, tags: dict[str, Any]) -> None:
        self.calls.append(["set_tags", dict(tags)])

    def log_dict(self, dictionary: dict[str, Any], artifact_file: str) -> None:
        self.calls.append(["log_dict", dictionary, artifact_file])


_REPLAYED = {"log_params": 2, "log_metrics": 2, "set_tags": 2, "log_dict": 3}


def replay(calls: object, tracker: Tracker) -> None:
    """Make the recorded calls again on tracker, in order, or refuse calls of another shape."""
    if not isinstance(calls, list):
        raise TrackingRefused("recorded calls must be a list")
    for call in calls:
        if (
            not isinstance(call, list)
            or not call
            or _REPLAYED.get(call[0]) != len(call)
            or not isinstance(call[1], dict)
            or (call[0] == "log_dict" and not isinstance(call[2], str))
        ):
            raise TrackingRefused("a recorded call is not one of the four tracker calls")
    for name, *arguments in calls:
        getattr(tracker, name)(*arguments)
