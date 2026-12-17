import json
import os
import sys
import types

import pytest

from fraud_detection.pipelines.tracking import (
    ASYNC_LOGGING,
    JOB_ENVIRONMENT,
    TELEMETRY_OFF,
    RecordingTracker,
    TrackingRefused,
    job_run,
    load_mlflow,
    payload_run,
    replay,
)


def complete(tracker):
    tracker.log_params({"approach": "mlp"})
    tracker.set_tags({"report_complete": "true"})


LINEAGE = {"code_commit": "a" * 40, "split_id": "c" * 64}


def test_a_complete_report_ends_finished_in_a_child_of_the_job_run(fake_mlflow):
    with job_run(fake_mlflow, LINEAGE) as payloads:
        job = fake_mlflow.active_run().info.run_id
        with payloads.open("screen-01") as tracker:
            complete(tracker)
            run_id = tracker.run_id
    assert fake_mlflow.runs[run_id] | {"params": None, "tags": None} == {
        "name": "screen-01",
        "parent": job,
        "status": "FINISHED",
        "params": None,
        "metrics": {},
        "tags": None,
        "artifacts": {},
    }
    assert fake_mlflow.runs[run_id]["params"] == {"approach": "mlp"}
    assert fake_mlflow.runs[run_id]["tags"] == {**LINEAGE, "report_complete": "true"}
    assert fake_mlflow.runs[job]["tags"] == LINEAGE
    assert fake_mlflow.runs[job]["status"] == "FINISHED"


def test_a_report_cannot_change_its_runs_lineage_tags(fake_mlflow):
    def relabel():
        with job_run(fake_mlflow, LINEAGE) as payloads, payloads.open("test-c") as tracker:
            tracker.set_tags({"split_id": "0" * 64, "report_complete": "true"})

    with pytest.raises(TrackingRefused, match="can't change its run's lineage tags"):
        relabel()
    run = fake_mlflow.named("test-c")
    assert (run["status"], run["tags"]) == ("FAILED", LINEAGE)


def test_a_report_cut_short_ends_failed_and_fails_the_job(fake_mlflow):
    def cut_short():
        with job_run(fake_mlflow, LINEAGE) as payloads, payloads.open("screen-01") as tracker:
            tracker.log_params({"approach": "mlp"})

    with pytest.raises(TrackingRefused, match="did not complete"):
        cut_short()
    assert fake_mlflow.named("screen-01")["status"] == "FAILED"
    assert fake_mlflow.runs[fake_mlflow.named("screen-01")["parent"]]["status"] == "FAILED"


def test_an_error_while_reporting_ends_the_run_failed_and_is_raised(fake_mlflow):
    def fail():
        with payload_run(fake_mlflow, "finalist-mlp") as tracker:
            tracker.log_params({"approach": "mlp"})
            raise KeyError("boom")

    with pytest.raises(KeyError):
        fail()
    assert fake_mlflow.named("finalist-mlp")["status"] == "FAILED"
    assert fake_mlflow.stack == []


def test_a_report_cannot_land_in_another_run(fake_mlflow):
    with payload_run(fake_mlflow, "finalist-mlp") as parent:
        with (
            pytest.raises(TrackingRefused, match="its own run"),
            payload_run(fake_mlflow, "finalist-mlp-seed-1") as child,
        ):
            parent.log_metrics({"average_precision": 0.5})
        complete(parent)
    assert child.run_id != parent.run_id
    assert fake_mlflow.runs[child.run_id]["status"] == "FAILED"
    assert fake_mlflow.runs[parent.run_id]["metrics"] == {}


@pytest.mark.parametrize("name", ["", "has space", "a/b", "x" * 101])
def test_a_payload_run_needs_a_plain_name(fake_mlflow, name):
    with pytest.raises(ValueError, match="name"), payload_run(fake_mlflow, name):
        pass
    assert fake_mlflow.runs == {}


def test_a_run_id_of_an_unexpected_form_is_refused(fake_mlflow, monkeypatch):
    start = fake_mlflow.start_run

    def odd_start(**arguments):
        run = start(**arguments)
        run.info.run_id = "../other"
        return run

    monkeypatch.setattr(fake_mlflow, "start_run", odd_start)
    with (
        pytest.raises(TrackingRefused, match="unexpected form"),
        payload_run(fake_mlflow, "screen-01"),
    ):
        pass
    assert [run["status"] for run in fake_mlflow.runs.values()] == ["FAILED"]


def test_mlflow_is_imported_with_telemetry_off(monkeypatch):
    module = types.ModuleType("mlflow")
    monkeypatch.setitem(sys.modules, "mlflow", module)
    for name in TELEMETRY_OFF:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv(ASYNC_LOGGING, raising=False)
    assert load_mlflow() is module
    assert {name: os.environ[name] for name in TELEMETRY_OFF} == TELEMETRY_OFF
    assert JOB_ENVIRONMENT[ASYNC_LOGGING] == "false"


@pytest.mark.parametrize("value", ["true", "True", "1"])
def test_async_logging_is_refused_before_mlflow_is_imported(monkeypatch, value):
    monkeypatch.delitem(sys.modules, "mlflow", raising=False)
    monkeypatch.setenv(ASYNC_LOGGING, value)
    with pytest.raises(TrackingRefused, match=ASYNC_LOGGING):
        load_mlflow()
    assert "mlflow" not in sys.modules


def test_recorded_calls_replay_the_same_report_after_a_json_round_trip():
    recorded = RecordingTracker()
    recorded.log_params({"approach": "mlp", "seed": 1})
    recorded.log_metrics({"recall": 0.5})
    recorded.log_dict({"rows": [1, 2]}, "report.json")
    recorded.set_tags({"report_complete": "true"})
    stored = json.loads(json.dumps(recorded.calls))
    replayed = RecordingTracker()
    replay(stored, replayed)
    assert replayed.calls == stored == recorded.calls


@pytest.mark.parametrize(
    "calls",
    [
        {"log_params": {}},
        [["log_params"]],
        [["log_params", {}, "extra"]],
        [["log_dict", {}, 3]],
        [["log_params", []]],
        [["end_run", {}]],
        [[]],
    ],
)
def test_replay_refuses_calls_of_another_shape_before_making_any(calls):
    tracker = RecordingTracker()
    with pytest.raises(TrackingRefused):
        replay([["set_tags", {"a": "b"}], *calls] if isinstance(calls, list) else calls, tracker)
    assert tracker.calls == []
