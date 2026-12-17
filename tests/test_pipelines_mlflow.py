"""The jobs' MLflow runs in a real local MLflow store (#46).

`make check` has no MLflow, so this file skips there. Run it with the job environment's pins:

    uv run --with mlflow-skinny==3.18.0 --with azureml-mlflow==1.62.0.post7 \
        python -m pytest tests/test_pipelines_mlflow.py
"""

import functools
import itertools
import json
from pathlib import Path

import pytest

from fraud_detection.pipelines.evaluate import BUNDLE_FOLDER, REPORT_NAME, evaluate_frozen
from fraud_detection.pipelines.plan import planned
from fraud_detection.pipelines.runs import train_run
from fraud_detection.pipelines.select import choices_for, run_step
from fraud_detection.pipelines.tracking import (
    ASYNC_LOGGING,
    TrackingRefused,
    job_run,
    load_mlflow,
)

pytest.importorskip("mlflow")


@pytest.fixture
def mlflow(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.setenv(ASYNC_LOGGING, "false")
    monkeypatch.delenv("MLFLOW_RUN_ID", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    module = load_mlflow()
    module.set_tracking_uri((tmp_path / "store").as_uri())
    module.set_experiment("fraud-detection")
    yield module
    while module.active_run() is not None:
        module.end_run()


def stored_runs(mlflow):
    """Every run in the store, by name."""
    client = mlflow.tracking.MlflowClient()
    experiment = client.get_experiment_by_name("fraud-detection")
    found = client.search_runs([experiment.experiment_id], max_results=1000)
    by_name = {}
    for run in found:
        name = run.data.tags["mlflow.runName"]
        assert name not in by_name, f"two runs are called {name}"
        by_name[name] = run
    return client, by_name


def artifacts(client, run):
    """The run's JSON artifacts, read back from the store."""
    found = {}
    for item in client.list_artifacts(run.info.run_id):
        path = client.download_artifacts(run.info.run_id, item.path)
        found[item.path] = json.loads(Path(path).read_text(encoding="utf-8"))
    return found


def test_a_seed_run_a_finalist_and_the_test_result_reach_a_real_store(walk, mlflow, tmp_path):
    seed_id = "screen-log_amount-focal"
    lineage = walk.lineage.to_json()
    with job_run(mlflow, lineage) as payloads:
        train_run(
            seed_id,
            choices=choices_for(seed_id, None, walk.lineage),
            lineage=walk.lineage,
            **walk.data,
            pretrained_folder=None,
            out_folder=tmp_path / "run",
            payloads=payloads,
            started=0.0,
            clock=lambda: 0.0,
        )
    assert planned(seed_id).stage == "screen"
    with job_run(mlflow, lineage) as payloads:
        run_step(
            "freeze",
            lineage=walk.lineage,
            run_folders=walk.run_folders("freeze"),
            previous_folder=walk.steps["configs"],
            **walk.data,
            out_folder=tmp_path / "freeze",
            payloads=payloads,
            clock=functools.partial(next, itertools.count()),
        )
    with job_run(mlflow, lineage) as payloads:
        evaluate_frozen(
            tmp_path / "freeze",
            lineage=walk.lineage,
            **walk.data,
            test_folder=walk.frozen.folders["test"],
            claims_folder=tmp_path / "claims",
            out_folder=tmp_path / "evaluation",
            payloads=payloads,
        )

    client, runs = stored_runs(mlflow)
    payload_names = {name for name, run in runs.items() if "mlflow.parentRunId" in run.data.tags}
    (test_name,) = (name for name in payload_names if name.startswith("test-"))
    finalists = {"finalist-mlp", "finalist-residual_mlp"}
    seeds = {f"{finalist}-seed{seed}" for finalist in finalists for seed in (1, 2, 3)}
    assert payload_names == {seed_id, test_name, *finalists, *seeds}
    assert len(runs) == len(payload_names) + 3, "one run per job holds its payloads"
    for name, run in runs.items():
        assert run.data.tags.items() >= lineage.items(), name
    for name in payload_names:
        run = runs[name]
        assert run.info.status == "FINISHED", name
        assert run.data.tags["report_complete"] == "true", name
        assert run.data.params, name
        assert run.data.metrics, name
    for seed in seeds:
        parent = runs[seed.rsplit("-seed", 1)[0]]
        assert runs[seed].data.tags["mlflow.parentRunId"] == parent.info.run_id

    seed = artifacts(client, runs[seed_id])
    assert set(seed) == {"validation_report.json", "validation_pr_curve.json"}
    assert seed["validation_report.json"]["partition"] == "validation"
    assert set(artifacts(client, runs["finalist-mlp"])) == {"finalist_summary.json"}
    test = artifacts(client, runs[test_name])
    assert set(test) == {"test_report.json", "test_pr_curve.json"}
    published = tmp_path / "evaluation" / BUNDLE_FOLDER / REPORT_NAME
    assert test["test_report.json"] == json.loads(published.read_text(encoding="utf-8"))
    assert runs[test_name].data.tags["partition"] == "test"


def test_a_report_cut_short_ends_failed_in_a_real_store(mlflow):
    with (
        job_run(mlflow, {"split_id": "c" * 64}) as payloads,
        pytest.raises(TrackingRefused, match="did not complete"),
        payloads.open("cut-short") as tracker,
    ):
        tracker.log_params({"hidden_units": 64})
    _client, runs = stored_runs(mlflow)
    assert runs["cut-short"].info.status == "FAILED"
    assert "report_complete" not in runs["cut-short"].data.tags
