"""The rendered training, evaluation and publication documents, run node by node here (#25, #78).

Each node's command comes from its component, with Azure ML's placeholders filled the way the
service fills them, and runs through `python -m fraud_detection.pipelines` in this process. Storage
addresses map to local folders, and the training documents can only reach the folders they bind,
so a test row read by training would fail here.
"""

import json
import re
import shlex
import shutil

import pytest

from fraud_detection.ingestion import source
from fraud_detection.pipelines import evaluate as evaluation
from fraud_detection.pipelines import runs
from fraud_detection.pipelines.__main__ import main
from fraud_detection.pipelines.driver import DriverRefused, model_tags
from fraud_detection.pipelines.evaluate import EVALUATION_NAME, REPORT_NAME, EvaluationRefused
from fraud_detection.pipelines.graph import (
    Target,
    components_from,
    render,
    split_paths,
    store_paths,
)
from fraud_detection.pipelines.plan import RUN_IDS, planned
from fraud_detection.splitting import split

_BINDING = re.compile(r"\$\{\{parent\.(inputs|outputs|jobs)\.(\w+)(?:\.outputs\.(\w+))?\}\}")
_OPTIONAL = re.compile(r"\$\[\[(.*?)\]\]")
_PLACEHOLDER = re.compile(r"\$\{\{(inputs|outputs)\.(\w+)\}\}")
WALK_EPOCHS = 2
OTHER_KIND = {"logit": "reconstruction_error", "reconstruction_error": "logit"}


class Workspace:
    """Runs a rendered pipeline document's nodes in dependency order, like Azure ML would."""

    def __init__(self, folder, read_component_yaml, mlflow, patch):
        self.folder, self.read, self.mlflow, self.patch = folder, read_component_yaml, mlflow, patch
        self.order = []

    def run(self, kind, store, code=0):
        text = (self.folder / f"{kind}.yml").read_text(encoding="utf-8")
        document = json.loads(text.partition("\n")[2])
        parent = {
            "inputs": {key: store[spec["path"]] for key, spec in document["inputs"].items()},
            "outputs": {key: store[spec["path"]] for key, spec in document["outputs"].items()},
        }
        for folder in parent["outputs"].values():
            folder.mkdir(parents=True, exist_ok=True)
        made, pending = {}, dict(document["jobs"])
        while pending:
            ready = [name for name, node in pending.items() if self._needs(node) <= set(made)]
            assert ready, f"{kind} has a cycle or a binding to a missing node"
            for name in ready:
                made[name] = self._node(kind, name, pending.pop(name), parent, made, code)

    @staticmethod
    def _needs(node):
        return {
            match.group(2)
            for value in node["inputs"].values()
            if (match := _BINDING.fullmatch(str(value))) and match.group(1) == "jobs"
        }

    def _node(self, kind, name, node, parent, made, code):
        component = self.read((self.folder / node["component"].removeprefix("file:")).resolve())
        values = {}
        for key in component["inputs"]:
            if key not in node["inputs"]:
                continue
            value = str(node["inputs"][key])
            match = _BINDING.fullmatch(value)
            if match is None:
                values["inputs", key] = value
            elif match.group(1) == "jobs":
                values["inputs", key] = str(made[match.group(2)][match.group(3)])
            else:
                values["inputs", key] = str(parent[match.group(1)][match.group(2)])
        outputs = {}
        for key in component["outputs"]:
            bound = node.get("outputs", {}).get(key)
            if bound is None:
                outputs[key] = self.folder.parent / "jobs" / kind / name / key
                outputs[key].mkdir(parents=True)
            else:
                match = _BINDING.fullmatch(bound)
                assert match, bound
                assert match.group(1) == "outputs", bound
                outputs[key] = parent["outputs"][match.group(2)]
            values["outputs", key] = str(outputs[key])
        for variable, value in node["environment_variables"].items():
            self.patch.setenv(variable, value)
        argv = shlex.split(_fill(component["command"], values))
        assert argv[:3] == ["python", "-m", "fraud_detection.pipelines"]
        assert main(argv[3:], load=lambda: self.mlflow) == code, f"{kind} node {name} exited"
        self.order.append(name)
        return outputs


def _fill(command, values):
    """Keep each optional `$[[...]]` part only when all of its placeholders are bound."""

    def optional(match):
        keys = [(m.group(1), m.group(2)) for m in _PLACEHOLDER.finditer(match.group(1))]
        return match.group(1) if all(key in values for key in keys) else ""

    command = _OPTIONAL.sub(optional, command)
    return _PLACEHOLDER.sub(lambda m: shlex.quote(values[m.group(1), m.group(2)]), command)


@pytest.fixture(scope="module")
def graph_walk(walked, read_component_yaml, tmp_path_factory):
    """The rendered graph, trained and tested once on the shared walk's synthetic split."""
    root = tmp_path_factory.mktemp("graph-walk")
    frozen, lineage = walked.frozen, walked.lineage
    rendered = root / "rendered"
    rendered.mkdir()
    for name, text in render(Target(lineage, "cpu-d8s-v3", components_from(rendered))).items():
        (rendered / name).write_text(text, encoding="utf-8")
    stored = store_paths(lineage)
    store = {split_paths(lineage.split_id)[role]: frozen.folders[role] for role in frozen.folders}
    for key in ("frozen", "claims", "evaluation"):
        store[stored[key]] = root / "store" / key
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(source, "KAGGLE_V3_SHA256", lineage.data_sha256)
        patch.setattr(split, "FROZEN_SPLIT_ID", lineage.split_id)
        patch.setattr(runs, "EPOCHS", WALK_EPOCHS)
        workspace = Workspace(rendered, read_component_yaml, type(walked.mlflow)(), patch)
        workspace.run("training", store)
        workspace.run("evaluation", store)
        workspace.tags = model_tags(store[stored["evaluation"]], lineage)
        # A retry of the same job finds the claim and the result in storage and never reads test.
        store[stored["evaluation"]] = root / "store" / "evaluation-retry"
        store[split_paths(lineage.split_id)["test"]] = root / "store" / "no-test-rows"
        (root / "store" / "no-test-rows").mkdir()
        workspace.run("evaluation", store)
        workspace.retried = model_tags(store[stored["evaluation"]], lineage)
    workspace.store, workspace.root, workspace.lineage = root / "store", root, lineage
    workspace.frozen = frozen
    return workspace


def test_the_rendered_graph_runs_every_planned_run_then_tests_the_winner(graph_walk):
    trained = [name for name in graph_walk.order if not name.startswith(("select_", "evaluate"))]
    assert sorted(trained) == sorted(run_id.replace("-", "_") for run_id in RUN_IDS)
    steps = [name for name in graph_walk.order if name.startswith("select_")]
    assert steps == ["select_setup", "select_finalists", "select_configs", "select_freeze"]
    assert graph_walk.order[-2:] == ["evaluate", "evaluate"]
    tracked = graph_walk.mlflow.runs.values()
    assert {run["name"] for run in tracked} >= set(RUN_IDS)
    assert all(run["status"] == "FINISHED" for run in tracked)
    lineage = graph_walk.lineage.to_json().items()
    assert all(run["tags"].items() >= lineage for run in tracked)
    tags = graph_walk.tags
    assert planned(tags["run_id"]).stage == "repeat"
    assert {key: tags[key] for key in graph_walk.lineage.to_json()} == graph_walk.lineage.to_json()
    assert (graph_walk.store / "frozen" / "frozen.json").is_file()
    assert any((graph_walk.store / "claims").iterdir())


def test_a_retried_test_reuses_the_first_result_without_test_rows(graph_walk):
    assert not any((graph_walk.store / "no-test-rows").iterdir())
    first = json.loads((graph_walk.store / "evaluation" / "evaluation.json").read_text())
    again = json.loads((graph_walk.store / "evaluation-retry" / "evaluation.json").read_text())
    assert (first["reused"], again["reused"]) == (False, True)
    assert graph_walk.retried == graph_walk.tags


def test_the_rendered_publication_publishes_a_stored_result_without_test_rows(
    graph_walk, read_component_yaml, monkeypatch, tmp_path
):
    """The evaluation job stores its result, then MLflow fails; the publication job publishes it."""
    lineage = graph_walk.lineage
    monkeypatch.setattr(source, "KAGGLE_V3_SHA256", lineage.data_sha256)
    monkeypatch.setattr(split, "FROZEN_SPLIT_ID", lineage.split_id)
    monkeypatch.setattr(runs, "EPOCHS", WALK_EPOCHS)
    tested = []
    real = evaluation.evaluate_with_reference

    def counted(*args, **kwargs):
        tested.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(evaluation, "evaluate_with_reference", counted)
    mlflow, failed = type(graph_walk.mlflow)(), []
    log_dict = mlflow.log_dict

    def flaky(dictionary, artifact_file):
        if artifact_file == REPORT_NAME and not failed:
            failed.append(artifact_file)
            raise ConnectionError("MLflow is unavailable")
        log_dict(dictionary, artifact_file)

    monkeypatch.setattr(mlflow, "log_dict", flaky)
    workspace = Workspace(graph_walk.folder, read_component_yaml, mlflow, monkeypatch)
    folders, stored = split_paths(lineage.split_id), store_paths(lineage)
    store = {folders[role]: graph_walk.frozen.folders[role] for role in graph_walk.frozen.folders}
    store[stored["frozen"]] = graph_walk.store / "frozen"
    for key in ("claims", "evaluation", "publication"):
        store[stored[key]] = tmp_path / key
    workspace.run("evaluation", store, code=2)
    assert len(tested) == 1
    assert not (tmp_path / "evaluation" / EVALUATION_NAME).exists()
    claims = {path.name: path.read_bytes() for path in (tmp_path / "claims").iterdir()}
    del store[folders["test"]]
    workspace.run("publication", store)
    assert len(tested) == 1
    assert {path.name: path.read_bytes() for path in (tmp_path / "claims").iterdir()} == claims
    assert model_tags(tmp_path / "publication", lineage) == graph_walk.tags
    record = json.loads((tmp_path / "publication" / EVALUATION_NAME).read_text())
    name = f"test-{lineage.split_id[:12]}"
    statuses = {key: run["status"] for key, run in mlflow.runs.items() if run["name"] == name}
    assert sorted(statuses.values()) == ["FAILED", "FINISHED"]
    assert statuses[record["mlflow_run_id"]] == "FINISHED"
    assert REPORT_NAME in mlflow.runs[record["mlflow_run_id"]]["artifacts"]


def test_model_tags_accepts_an_unchanged_copy(graph_walk, walk, tmp_path):
    assert (
        model_tags(_tampered(graph_walk, tmp_path, lambda record: None), graph_walk.lineage)
        == graph_walk.tags
    )


def _tampered(graph_walk, tmp_path, edit):
    folder = tmp_path / "evaluation"
    shutil.copytree(graph_walk.store / "evaluation", folder)
    path = folder / "evaluation.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    edit(record)
    path.write_text(json.dumps(record), encoding="utf-8")
    return folder


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda r: r.update(extra=1), "expected fields"),
        (lambda r: r["lineage"].update(code_commit="e" * 40), "not this commit's evaluation"),
        (lambda r: r.update(format="other"), "not this commit's evaluation"),
        (lambda r: r.update(run_id="screen-01"), "not a planned repeat run"),
        (lambda r: r.update(model_version=r["run_id"] + "-xyz"), "<run ID>-<12 hex>"),
        (lambda r: r.update(transform_id="ab"), "transform_id is not 64 hexadecimal"),
        (lambda r: r.update(model_sha256="ab"), "model_sha256 is not 64 hexadecimal"),
        (lambda r: r.update(replay_plan_id=None), "replay_plan_id is not 64 hexadecimal"),
        (lambda r: r.update(model_sha256="0" * 64), "digest does not match its model version"),
        (lambda r: r.update(threshold=1), "threshold is not a finite number"),
        (lambda r: r.update(threshold=True), "threshold is not a finite number"),
        (lambda r: r.update(mlflow_run_id="a run"), "mlflow_run_id is not an MLflow run ID"),
        (lambda r: r.update(mlflow_run_id=None), "mlflow_run_id is not an MLflow run ID"),
        (lambda r: r.pop("mlflow_run_id"), "expected fields"),
    ],
)
def test_model_tags_refuses_an_evaluation_that_was_changed(
    graph_walk, walk, tmp_path, edit, message
):
    folder = _tampered(graph_walk, tmp_path, edit)
    with pytest.raises(DriverRefused, match=re.escape(message)):
        model_tags(folder, graph_walk.lineage)


def _another_checkpoint(record):
    digest = "1" * 64 if record["model_sha256"].startswith("0" * 12) else "0" * 64
    record.update(model_sha256=digest, model_version=f"{record['run_id']}-{digest[:12]}")


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda r: r.update(fingerprint="0" * 64), "differs from its tags: fingerprint$"),
        (lambda r: r.update(threshold=r["threshold"] / 2), "differs from its tags: threshold$"),
        (
            lambda r: r.update(score_kind=OTHER_KIND[r["score_kind"]]),
            "differs from its tags: score_kind$",
        ),
        (_another_checkpoint, "not a valid frozen winner"),
    ],
)
def test_model_tags_refuses_an_evaluation_that_names_another_bundle(
    graph_walk, walk, tmp_path, edit, message
):
    folder = _tampered(graph_walk, tmp_path, edit)
    with pytest.raises(EvaluationRefused, match=message):
        model_tags(folder, graph_walk.lineage)
