import hashlib
import json
import shutil
from collections import Counter

import pytest
import torch

from fraud_detection.features import FEATURE_COLUMNS
from fraud_detection.pipelines import evaluate as evaluation
from fraud_detection.pipelines.evaluate import (
    BUNDLE_FOLDER,
    CLAIM_NAME,
    EVALUATION_NAME,
    MODEL_TAGS,
    REPLAY_FOLDER,
    REPORT_NAME,
    RESULT_NAME,
    EvaluationRefused,
    evaluate_frozen,
    fingerprint,
    load_scoring_model,
    publish_stored,
    scoring_tags,
)
from fraud_detection.pipelines.runs import MODEL_NAME, RUN_FILES
from fraud_detection.pipelines.select import FROZEN_NAME, RUNS_FOLDER
from fraud_detection.pipelines.tracking import job_run
from fraud_detection.scoring import PLAN_NAME, ReplayRefused, handle_request
from fraud_detection.splitting.partitions import _read_partition, load_manifest


class Evaluations:
    """Runs the evaluation job on the shared walk's frozen winner, with its own claims folder."""

    def __init__(self, walk, tmp_path, mlflow):
        self.walk, self.root, self.mlflow = walk, tmp_path, mlflow
        self.claims = tmp_path / "claims"
        # A copy of the test partition, so a test can take it away.
        self.test = tmp_path / "test"
        shutil.copytree(walk.frozen.folders["test"], self.test)
        self.outs = 0

    def run(self, *, frozen=None, out=None):
        self.outs += 1
        with job_run(self.mlflow, self.walk.lineage.to_json()) as payloads:
            return evaluate_frozen(
                frozen or self.walk.steps["freeze"],
                lineage=self.walk.lineage,
                **self.walk.data,
                test_folder=self.test,
                claims_folder=self.claims,
                out_folder=out or self.out(),
                payloads=payloads,
            )

    def publish(self):
        """What the publication job runs: no test folder at all (#78)."""
        self.outs += 1
        with job_run(self.mlflow, self.walk.lineage.to_json()) as payloads:
            return publish_stored(
                self.walk.steps["freeze"],
                lineage=self.walk.lineage,
                **self.walk.data,
                claims_folder=self.claims,
                out_folder=self.out(),
                payloads=payloads,
            )

    def out(self, number=None):
        return self.root / f"out{number or self.outs}"

    def take_test_away(self):
        shutil.rmtree(self.test)
        self.test.mkdir()

    def frozen_copy(self, edit=None):
        folder = self.root / "frozen"
        shutil.copytree(self.walk.steps["freeze"], folder)
        if edit:
            record = json.loads((folder / FROZEN_NAME).read_text(encoding="utf-8"))
            edit(record)
            (folder / FROZEN_NAME).write_text(json.dumps(record), encoding="utf-8")
        return folder


@pytest.fixture
def evaluations(walk, tmp_path, fake_mlflow):
    return Evaluations(walk, tmp_path, fake_mlflow)


def frozen_record(walk):
    return json.loads((walk.steps["freeze"] / FROZEN_NAME).read_text(encoding="utf-8"))


def test_the_frozen_winner_is_tested_once_and_published(evaluations, walk, fake_mlflow):
    evaluated = evaluations.run()
    frozen = frozen_record(walk)
    winner = frozen["winner"]
    assert not evaluated.reused
    assert evaluated.fingerprint == fingerprint(frozen)
    assert (evaluated.model_version, evaluated.threshold) == (
        winner["model_version"],
        winner["threshold"],
    )
    assert evaluated.report["model_version"] == winner["model_version"]
    assert evaluated.report["partition"] == "test"
    assert evaluated.report["rows"]["total"] == 400
    assert evaluated.report["refusals"]["rows"] == len(walk.frozen.edited) == 5
    bundle = evaluations.out() / BUNDLE_FOLDER
    for name in RUN_FILES:
        assert (bundle / name).read_bytes() == (walk.runs[winner["run_id"]] / name).read_bytes()
    assert json.loads((bundle / FROZEN_NAME).read_text()) == frozen
    assert json.loads((bundle / REPORT_NAME).read_text()) == evaluated.report
    assert sorted(path.name for path in bundle.iterdir()) == sorted(
        [*RUN_FILES, FROZEN_NAME, REPORT_NAME]
    )
    plan = (evaluations.out() / REPLAY_FOLDER / PLAN_NAME).read_bytes()
    assert plan == (evaluations.claims / PLAN_NAME).read_bytes()
    assert json.loads(plan)["plan_id"] == evaluated.replay_plan_id
    record = json.loads((evaluations.out() / EVALUATION_NAME).read_text())
    assert record["fingerprint"] == evaluated.fingerprint
    assert record["transform_id"] == evaluated.transform_id
    assert sorted(path.name for path in evaluations.claims.iterdir()) == sorted(
        [CLAIM_NAME, PLAN_NAME, RESULT_NAME]
    )
    run = fake_mlflow.named(f"test-{walk.lineage.split_id[:12]}")
    assert (run["status"], run["tags"]["partition"]) == ("FINISHED", "test")
    assert run["artifacts"][REPORT_NAME] == evaluated.report
    assert record["mlflow_run_id"] == evaluated.mlflow_run_id
    assert fake_mlflow.runs[evaluated.mlflow_run_id] is run


def test_the_bundle_loads_only_with_the_tags_that_name_its_files(evaluations):
    evaluated = evaluations.run()
    bundle = evaluations.out() / BUNDLE_FOLDER
    record = json.loads((evaluations.out() / EVALUATION_NAME).read_text())
    tags = scoring_tags(record)
    assert set(tags) == set(MODEL_TAGS)
    assert all(isinstance(value, str) for value in tags.values())
    assert tags["model_sha256"] == hashlib.sha256((bundle / MODEL_NAME).read_bytes()).hexdigest()
    model = load_scoring_model(bundle, tags)
    assert (model.model_version, model.threshold) == (evaluated.model_version, evaluated.threshold)
    for key, other in (
        ("fingerprint", "0" * 64),
        ("model_version", "other-1"),
        ("score_kind", "other"),
        ("threshold", "0.123456789"),
    ):
        with pytest.raises(EvaluationRefused, match=f"differs from its tags: {key}$"):
            load_scoring_model(bundle, {**tags, key: other})
    for key in ("model_sha256", "transform_id", "split_id"):
        with pytest.raises(EvaluationRefused, match="not a valid frozen winner"):
            load_scoring_model(bundle, {**tags, key: "0" * 64})
    with pytest.raises(EvaluationRefused, match="not a valid frozen winner"):
        load_scoring_model(bundle, {key: tags[key] for key in MODEL_TAGS if key != "threshold"})


def test_a_checkpoint_other_than_the_tagged_one_is_never_read_by_pytorch(evaluations, monkeypatch):
    evaluations.run()
    tags = scoring_tags(json.loads((evaluations.out() / EVALUATION_NAME).read_text()))
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: pytest.fail("read by PyTorch"))
    with pytest.raises(EvaluationRefused, match="not a valid frozen winner"):
        load_scoring_model(evaluations.out() / BUNDLE_FOLDER, {**tags, "model_sha256": "0" * 64})


def test_a_bundle_with_its_threshold_edited_after_the_test_is_refused(evaluations, tmp_path):
    evaluations.run()
    tags = scoring_tags(json.loads((evaluations.out() / EVALUATION_NAME).read_text()))
    bundle = tmp_path / "edited"
    shutil.copytree(evaluations.out() / BUNDLE_FOLDER, bundle)
    frozen = json.loads((bundle / FROZEN_NAME).read_text(encoding="utf-8"))
    frozen["winner"]["threshold"] = 0.01
    (bundle / FROZEN_NAME).write_text(json.dumps(frozen), encoding="utf-8")
    with pytest.raises(EvaluationRefused, match="differs from its tags: fingerprint, threshold"):
        load_scoring_model(bundle, tags)


def test_a_retry_publishes_the_stored_result_without_reading_test(evaluations, fake_mlflow):
    first = evaluations.run()
    evaluations.take_test_away()
    again = evaluations.run()
    assert again.reused
    assert (again.report, again.replay_plan_id) == (first.report, first.replay_plan_id)
    for name in (REPORT_NAME, FROZEN_NAME, *RUN_FILES):
        first_file = evaluations.out(1) / BUNDLE_FOLDER / name
        assert (evaluations.out(2) / BUNDLE_FOLDER / name).read_bytes() == first_file.read_bytes()
    tests = [run for run in fake_mlflow.runs.values() if str(run["name"]).startswith("test-")]
    assert [run["metrics"] for run in tests[1:]] == [tests[0]["metrics"]]


def _report_fails_once(mlflow, monkeypatch):
    """Make the first upload of the test report fail, as when MLflow is briefly unavailable."""
    log_dict, failed = mlflow.log_dict, []

    def flaky(dictionary, artifact_file):
        if artifact_file == REPORT_NAME and not failed:
            failed.append(artifact_file)
            raise ConnectionError("MLflow is unavailable")
        log_dict(dictionary, artifact_file)

    monkeypatch.setattr(mlflow, "log_dict", flaky)


def test_a_result_stored_before_mlflow_failed_is_published_without_test(
    evaluations, walk, fake_mlflow, monkeypatch
):
    _report_fails_once(fake_mlflow, monkeypatch)
    with pytest.raises(ConnectionError):
        evaluations.run()
    assert not (evaluations.out(1) / EVALUATION_NAME).exists()
    stored = {path.name: path.read_bytes() for path in evaluations.claims.iterdir()}
    assert sorted(stored) == sorted([CLAIM_NAME, PLAN_NAME, RESULT_NAME])
    shutil.rmtree(evaluations.test)
    monkeypatch.setattr(evaluation, "evaluate_with_reference", lambda *a, **k: pytest.fail("read"))
    published = evaluations.publish()
    assert published.reused
    tested = json.loads((evaluations.out(1) / BUNDLE_FOLDER / REPORT_NAME).read_text())
    assert published.report == tested
    assert {path.name: path.read_bytes() for path in evaluations.claims.iterdir()} == stored
    record = json.loads((evaluations.out(2) / EVALUATION_NAME).read_text())
    assert (record["reused"], record["mlflow_run_id"]) == (True, published.mlflow_run_id)
    name = f"test-{walk.lineage.split_id[:12]}"
    tests = {key: run for key, run in fake_mlflow.runs.items() if run["name"] == name}
    assert [run["status"] for run in tests.values()] == ["FAILED", "FINISHED"]
    finished = tests[published.mlflow_run_id]
    assert (finished["status"], finished["artifacts"][REPORT_NAME]) == ("FINISHED", tested)


def test_publishing_refuses_when_no_job_claimed_test(evaluations):
    with pytest.raises(EvaluationRefused, match="no stored result to publish; the owner decides"):
        evaluations.publish()
    assert not evaluations.claims.exists()
    assert not (evaluations.out() / EVALUATION_NAME).exists()


def test_publishing_refuses_a_claim_without_a_result(evaluations, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(evaluation, "evaluate_with_reference", lambda *a, **k: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            evaluations.run()
    with pytest.raises(EvaluationRefused, match="no result was written"):
        evaluations.publish()
    assert sorted(path.name for path in evaluations.claims.iterdir()) == [CLAIM_NAME]


def test_a_claim_without_a_result_is_refused(evaluations, monkeypatch):
    def interrupted(*args, **kwargs):
        raise RuntimeError("the node was preempted")

    with monkeypatch.context() as patch:
        patch.setattr(evaluation, "evaluate_with_reference", interrupted)
        with pytest.raises(RuntimeError, match="preempted"):
            evaluations.run()
    assert sorted(path.name for path in evaluations.claims.iterdir()) == [CLAIM_NAME]
    with pytest.raises(EvaluationRefused, match="no result was written"):
        evaluations.run()
    assert not evaluations.out().exists()


def test_a_claim_for_another_winner_is_refused(evaluations):
    evaluations.claims.mkdir()
    (evaluations.claims / CLAIM_NAME).write_text(json.dumps({"fingerprint": "0" * 64}))
    evaluations.take_test_away()
    with pytest.raises(EvaluationRefused, match="another frozen winner"):
        evaluations.run()


def test_a_result_without_its_claim_is_refused(evaluations):
    evaluations.run()
    (evaluations.claims / CLAIM_NAME).unlink()
    evaluations.take_test_away()
    with pytest.raises(EvaluationRefused, match=r"without claim\.json"):
        evaluations.run()


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (
            lambda frozen: frozen["winner"].update(threshold=frozen["winner"]["threshold"] + 1e-9),
            "rebuilt",
        ),
        (lambda frozen: frozen["winner"].update(run_id="repeat-1-seed3"), "rebuilt"),
        (lambda frozen: frozen["finalists"].reverse(), "rebuilt"),
        (lambda frozen: frozen["scoring_seconds"].pop("repeat-2-seed1"), "scoring time"),
        (lambda frozen: frozen.update(step="configs"), "not a selection record"),
    ],
)
def test_a_changed_frozen_record_is_refused_before_test_is_claimed(evaluations, edit, match):
    frozen = evaluations.frozen_copy(edit)
    with pytest.raises(EvaluationRefused, match=match):
        evaluations.run(frozen=frozen)
    assert not evaluations.claims.exists()


def test_a_swapped_repeat_run_is_refused_before_test_is_claimed(evaluations):
    frozen = evaluations.frozen_copy()
    runs = frozen / RUNS_FOLDER
    shutil.rmtree(runs / "repeat-1-seed2")
    shutil.copytree(runs / "repeat-1-seed1", runs / "repeat-1-seed2")
    with pytest.raises(EvaluationRefused, match="repeat-1-seed2"):
        evaluations.run(frozen=frozen)
    assert not evaluations.claims.exists()


def test_a_tie_broken_by_scoring_time_is_broken_as_it_was_frozen(evaluations, walk, tmp_path):
    # Every repeat run catches the same fraud with the same false alarms on this synthetic split,
    # so only scoring times order them. Seed 1 scores in 3 ticks, seed 2 in 1 and seed 3 in 2.
    seconds = {1: 3, 2: 1, 3: 2}
    times, now = [], 0
    for _slot in (1, 2):
        for seed in (1, 2, 3):
            for _timing in range(3):
                times += [now, now + seconds[seed]]
                now += seconds[seed]
    walk.select("freeze", out=tmp_path / "freeze", clock=iter(times).__next__)
    frozen = json.loads((tmp_path / "freeze" / FROZEN_NAME).read_text())
    rows = frozen["reports"]["freeze"]
    assert (
        len({(r["true_positives"], r["false_positives"], r["average_precision"]) for r in rows})
        == 1
    )
    for finalist in frozen["finalists"]:
        assert [run_id[-1] for run_id in finalist["runs_best_first"]] == ["2", "3", "1"]
    assert frozen["winner"]["run_id"].endswith("-seed3")
    evaluated = evaluations.run(frozen=tmp_path / "freeze")
    assert evaluated.model_version == frozen["winner"]["model_version"]


def test_a_refused_replay_plan_fails_the_job_after_the_report_is_published(
    evaluations, monkeypatch
):
    def refused(reference):
        raise ReplayRefused("the test partition has 40 rows, fewer than 100")

    monkeypatch.setattr(evaluation, "replay_plan", refused)
    with pytest.raises(
        EvaluationRefused,
        match=r"published in MLflow run run\d{4}, but the endpoint has no replay plan: the test"
        " partition has 40 rows",
    ):
        evaluations.run()
    assert (evaluations.out() / BUNDLE_FOLDER / REPORT_NAME).exists()
    record = json.loads((evaluations.out() / EVALUATION_NAME).read_text())
    assert evaluations.mlflow.runs[record["mlflow_run_id"]]["artifacts"][REPORT_NAME]
    assert not (evaluations.claims / PLAN_NAME).exists()
    evaluations.take_test_away()
    with pytest.raises(EvaluationRefused, match="no replay plan"):
        evaluations.run()


def test_the_published_bundle_refuses_exactly_the_test_rows_the_report_counts(evaluations, walk):
    # The walk put 5 test rows outside the train range (D-123, #130): the endpoint's model must
    # refuse those rows and no others, the report must count them apart, and none is replayed.
    evaluated = evaluations.run()
    record = json.loads((evaluations.out() / EVALUATION_NAME).read_text())
    model = load_scoring_model(evaluations.out() / BUNDLE_FOLDER, scoring_tags(record))
    manifest = load_manifest(walk.frozen.folders["manifest"], split_id=walk.lineage.split_id)
    test = _read_partition(manifest, "test", evaluations.test)

    rows = zip(
        test.row_ids.tolist(),
        model.refused_rows(test.features),
        test.labels.tolist(),
        test.features.tolist(),
        strict=True,
    )
    refused = {row_id: (reason, label, raw) for row_id, reason, label, raw in rows if reason}
    assert sorted(refused) == sorted(walk.frozen.edited)
    labels = [label for _, label, _ in refused.values()]
    refusals = evaluated.report["refusals"]
    assert refusals == {
        "rows": 5,
        "fraud": labels.count(1),
        "legitimate": labels.count(0),
        "reasons": dict(Counter(reason for reason, _, _ in refused.values())),
    }
    assert (refusals["fraud"], refusals["legitimate"]) == (2, 3)
    assert refusals["reasons"] == {
        "Amount is more than 2 times the largest train Amount": 4,
        "V1 is more than 5 times its largest train distance from the train mean": 1,
    }
    assert evaluated.report["rows"]["total"] == 400
    run = evaluations.mlflow.runs[evaluated.mlflow_run_id]
    assert run["metrics"]["test_refused_rows"] == 5.0
    assert run["artifacts"][REPORT_NAME]["refusals"] == refusals

    plan = json.loads((evaluations.claims / PLAN_NAME).read_text())
    assert plan["plan_id"] == evaluated.replay_plan_id
    assert not refused.keys() & {case["row_id"] for case in plan["cases"]}
    # Sent alone as a payment, each refused row gets the endpoint's 400 with its reason.
    for row_id, (reason, _, raw) in refused.items():
        payment = dict(zip(FEATURE_COLUMNS, raw, strict=True), transaction_id=f"row-{row_id}")
        assert handle_request(model, json.dumps(payment)) == (400, json.dumps({"error": reason}))


def test_the_output_folder_must_be_new_and_apart(evaluations, walk):
    evaluations.run()
    with pytest.raises(EvaluationRefused, match="already holds"):
        evaluations.run(out=evaluations.out(1))
    with pytest.raises(EvaluationRefused, match="apart"):
        evaluations.run(out=walk.steps["freeze"] / "out")
