import json
import logging
import os
import subprocess
import sys
import types
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest

from fraud_detection.ingestion.registration import AzureCallFailed
from fraud_detection.pipelines import driver
from fraud_detection.pipelines.__main__ import main
from fraud_detection.pipelines.driver import (
    COMPLETED,
    MODEL_NAME,
    POLL_SECONDS,
    AzureMLJobs,
    Cluster,
    DriverRefused,
    JobInfo,
    Owner,
    check_cluster,
    clean_commit,
    register_model,
)
from fraud_detection.pipelines.evaluate import BUNDLE_FILES
from fraud_detection.pipelines.graph import Target, job_names, render, store_paths
from fraud_detection.pipelines.runs import Lineage
from fraud_detection.workspace.config import load_settings

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ROOT / "azureml" / "workspace.toml"
LINEAGE = Lineage("a" * 40, "b" * 64, "c" * 64, "d" * 64)
NAMES = job_names(LINEAGE)
PRIVATE = (
    'subscription_id = "11111111-2222-3333-4444-555555555555"\n'
    'resource_group = "rg-synthetic-fraud-demo"\n'
    'workspace_name = "mlw-synthetic-fraud-demo"\n'
)


class FakeJobs:
    """A workspace whose jobs step through the statuses a test gives them, one per poll."""

    def __init__(self, settings=None, **existing):
        self.statuses, self.tags = {}, {}
        self.submitted, self.registered, self.downloads, self.uploads = [], [], [], []
        self.after_submit = {}
        self.node_statuses = {}
        self.outputs = {}
        self.model_versions = []
        # Archived versions are listed only on request; unlisted ones are stored but listed late,
        # and pending ones only in the list of every version so far.
        self.archived_models, self.unlisted_models, self.pending_models = [], [], []
        compute = (settings or load_settings(SETTINGS)).compute
        self.live = Cluster(
            compute.size,
            compute.min_instances,
            compute.max_instances,
            compute.idle_time_before_scale_down,
        )
        for name, statuses in existing.items():
            self.add(NAMES[name], *statuses)

    def add(self, name, *statuses, tags=None):
        self.statuses[name] = list(statuses)
        self.tags[name] = LINEAGE.to_json() if tags is None else tags

    def get(self, name):
        if name not in self.statuses:
            return None
        queue = self.statuses[name]
        status = queue.pop(0) if len(queue) > 1 else queue[0]
        return JobInfo(status, dict(self.tags[name]))

    def submit(self, document, name):
        header, _, body = Path(document).read_text(encoding="utf-8").partition("\n")
        assert header.startswith("# Generated")
        spec = json.loads(body)
        assert spec["name"] == name
        self.submitted.append(name)
        self.add(name, *self.after_submit.get(name, ("Running", COMPLETED)), tags=spec["tags"])

    def nodes(self, name):
        return list(self.node_statuses.get(name, ()))

    def download(self, name, output, destination):
        self.downloads.append((name, output))
        folder = destination / "named-outputs" / output
        folder.mkdir(parents=True)
        for file_name, text in self.outputs.get((name, output), {}).items():
            (folder / file_name).parent.mkdir(parents=True, exist_ok=True)
            (folder / file_name).write_text(text, encoding="utf-8")
        return folder

    def cluster(self, name):
        return self.live

    def models(self, name, view="active"):
        assert name == MODEL_NAME
        if view == "active":
            return list(self.model_versions)
        if view == "archived":
            return list(self.archived_models)
        assert view == "all"
        return self.model_versions + self.archived_models + self.pending_models

    def register_model(self, name, path, tags, description):
        self.registered.append((name, path, tags))
        # What Azure ML would upload: the folder's files as they are now.
        self.uploads.append(
            {file.name: file.read_text(encoding="utf-8") for file in Path(path).glob("*")}
        )
        stored = (
            self.model_versions + self.archived_models + self.unlisted_models + self.pending_models
        )
        version = str(max((int(number) for number, _ in stored), default=0) + 1)
        self.model_versions.append((version, dict(tags)))
        return version

    def data_assets(self):
        return "data assets"


@pytest.fixture
def owner(tmp_path):
    sleeps = []
    out = tmp_path / "rendered"
    out.mkdir()
    for name, text in render(Target(LINEAGE, "cpu-d8s-v3", "../components")).items():
        (out / name).write_text(text, encoding="utf-8")
    made = Owner(connect=None, commit=lambda: LINEAGE.code_commit, sleep=sleeps.append, out=out)
    return SimpleNamespace(owner=made, sleeps=sleeps, target=Target(LINEAGE, "cpu-d8s-v3", ""))


@pytest.fixture
def registered(monkeypatch):
    calls = []

    def register(assets, report, uri):
        calls.append((assets, report, uri))
        return SimpleNamespace(action="created")

    monkeypatch.setattr(driver, "register_validated_csv", register)
    return calls


def test_prepare_ingests_registers_the_checked_csv_then_splits(owner, registered, capsys):
    jobs = FakeJobs()
    jobs.outputs[(NAMES["ingest"], "report")] = {"report.json": '{"checked": true}'}
    driver.prepare(jobs, owner.target, owner.owner)
    assert jobs.submitted == [NAMES["ingest"], NAMES["split"]]
    assert registered == [
        ("data assets", {"checked": True}, store_paths(LINEAGE)["ingest_data"] + "creditcard.csv")
    ]
    assert owner.sleeps == [POLL_SECONDS, POLL_SECONDS]
    out = capsys.readouterr().out
    assert f"{NAMES['ingest']}: submitted\n{NAMES['ingest']}: Running\n" in out
    assert "creditcardfraud version 1: created" in out


def test_prepare_again_reuses_finished_jobs_from_any_commit(owner, registered, capsys):
    jobs = FakeJobs()
    other_commit = {**LINEAGE.to_json(), "code_commit": "e" * 40}
    jobs.add(NAMES["ingest"], COMPLETED, tags=other_commit)
    jobs.add(NAMES["split"], COMPLETED, tags=other_commit)
    jobs.outputs[(NAMES["ingest"], "report")] = {"report.json": "{}"}
    driver.prepare(jobs, owner.target, owner.owner)
    assert jobs.submitted == []
    assert len(registered) == 1
    assert capsys.readouterr().out.count("already submitted, so it is not submitted again") == 2


class Checkout:
    """A checkout that moves to another commit, or gets changes, while a job runs."""

    def __init__(self, change):
        self.change, self.head, self.dirty = change, LINEAGE.code_commit, False

    def commit(self):
        if self.dirty and self.change == "ignored":
            raise driver.IgnoredFilesInSrc
        if self.dirty:
            raise DriverRefused("src/ or components/ has changes; commit them, then run again")
        return self.head

    def sleep(self, seconds):
        if self.change == "moved":
            self.head = "e" * 40
        else:
            self.dirty = True


NOT_SUBMITTED = f"was not submitted: .* no longer commit {LINEAGE.code_commit}; check it out"


@pytest.mark.parametrize("change", ["moved", "dirty"])
def test_a_checkout_that_changes_during_ingest_submits_no_split(owner, registered, change):
    checkout = Checkout(change)
    moving = Owner(connect=None, commit=checkout.commit, sleep=checkout.sleep, out=owner.owner.out)
    jobs = FakeJobs()
    jobs.outputs[(NAMES["ingest"], "report")] = {"report.json": "{}"}
    with pytest.raises(DriverRefused, match=f"{NAMES['split']} {NOT_SUBMITTED}"):
        driver.prepare(jobs, owner.target, moving)
    assert jobs.submitted == [NAMES["ingest"]]


@pytest.mark.parametrize("change", ["moved", "dirty"])
def test_a_checkout_that_changes_during_training_submits_no_test(owner, change):
    checkout = Checkout(change)
    moving = Owner(connect=None, commit=checkout.commit, sleep=checkout.sleep, out=owner.owner.out)
    jobs = FakeJobs(split=[COMPLETED])
    driver.train(jobs, owner.target, moving)
    with pytest.raises(DriverRefused, match=f"{NAMES['evaluation']} {NOT_SUBMITTED}"):
        driver.evaluate(jobs, owner.target, moving)
    assert jobs.submitted == [NAMES["training"]]


def test_a_file_git_ignores_in_src_during_training_submits_no_test_and_says_so(owner):
    checkout = Checkout("ignored")
    moving = Owner(connect=None, commit=checkout.commit, sleep=checkout.sleep, out=owner.owner.out)
    jobs = FakeJobs(split=[COMPLETED])
    driver.train(jobs, owner.target, moving)
    with pytest.raises(DriverRefused) as refused:
        driver.evaluate(jobs, owner.target, moving)
    assert str(refused.value).startswith(
        f"{NAMES['evaluation']} was not submitted: src/ holds files that Git ignores"
    )
    assert jobs.submitted == [NAMES["training"]]


def test_a_failed_preparation_job_is_not_submitted_again(owner, registered):
    jobs = FakeJobs(ingest=["Failed"])
    with pytest.raises(DriverRefused, match="ended Failed: its report says why"):
        driver.prepare(jobs, owner.target, owner.owner)
    assert jobs.submitted == []
    assert registered == []


@pytest.mark.parametrize("split", [None, ["Running"], ["Failed"]])
def test_train_refuses_until_the_split_completed(owner, split):
    jobs = FakeJobs(**({} if split is None else {"split": split}))
    with pytest.raises(DriverRefused, match="has not completed; run prepare first"):
        driver.train(jobs, owner.target, owner.owner)
    assert jobs.submitted == []


def test_train_refuses_a_split_of_other_data(owner):
    jobs = FakeJobs()
    jobs.add(NAMES["split"], COMPLETED, tags={**LINEAGE.to_json(), "data_sha256": "f" * 64})
    with pytest.raises(DriverRefused, match="has another data_sha256 than this checkout"):
        driver.train(jobs, owner.target, owner.owner)


def test_train_submits_the_one_training_job_and_waits_for_it(owner, capsys):
    jobs = FakeJobs(split=[COMPLETED])
    jobs.after_submit[NAMES["training"]] = ("Queued", "Running", "Running", COMPLETED)
    driver.train(jobs, owner.target, owner.owner)
    assert jobs.submitted == [NAMES["training"]]
    assert owner.sleeps == [POLL_SECONDS] * 3
    lines = capsys.readouterr().out.splitlines()
    assert lines == [
        f"{NAMES['training']}: {s}" for s in ("submitted", "Queued", "Running", COMPLETED)
    ]


def test_train_again_waits_for_the_running_job_instead_of_submitting(owner, capsys):
    jobs = FakeJobs(split=[COMPLETED], training=["Running", COMPLETED])
    driver.train(jobs, owner.target, owner.owner)
    assert jobs.submitted == []
    assert "already submitted, so it is not submitted again" in capsys.readouterr().out


@pytest.mark.parametrize("ending", ["Failed", "Canceled", "NotResponding"])
def test_a_training_job_that_did_not_complete_is_never_submitted_again(owner, capsys, ending):
    jobs = FakeJobs(split=[COMPLETED], training=[ending])
    jobs.node_statuses[NAMES["training"]] = [
        ("screen_mlp", COMPLETED),
        ("select_setup", ending),
        ("compare_autoencoder", "Canceled"),
        ("see https://example.invalid/secret", "Failed"),
        ("search_1_01", "Failed: https://example.invalid"),
    ]
    with pytest.raises(DriverRefused, match=r"limits are exhausted; ask the owner \(decision #9\)"):
        driver.train(jobs, owner.target, owner.owner)
    assert jobs.submitted == []
    out = capsys.readouterr().out
    assert f"  select_setup: {ending}\n  compare_autoencoder: Canceled\n" in out
    assert "  search_1_01: unknown\n" in out
    assert "screen_mlp" not in out
    assert "example.invalid" not in out


def test_a_training_job_from_another_commit_names_the_commit_to_check_out(owner):
    jobs = FakeJobs(split=[COMPLETED])
    jobs.add(NAMES["training"], "Running", tags={**LINEAGE.to_json(), "code_commit": "e" * 40})
    with pytest.raises(DriverRefused, match=f"submitted from commit {'e' * 40}; check it out"):
        driver.train(jobs, owner.target, owner.owner)
    jobs.add(NAMES["training"], "Running", tags={**LINEAGE.to_json(), "code_commit": "x"})
    with pytest.raises(DriverRefused, match="has another code_commit than this checkout") as error:
        driver.train(jobs, owner.target, owner.owner)
    assert "x" not in str(error.value).split("another")[0]
    jobs.add(NAMES["training"], "Running", tags={**LINEAGE.to_json(), "environment_sha256": "0"})
    with pytest.raises(DriverRefused, match="has another environment_sha256"):
        driver.train(jobs, owner.target, owner.owner)
    assert jobs.submitted == []


def test_a_job_that_disappears_or_shows_an_odd_status_is_handled_safely(owner, capsys):
    jobs = FakeJobs(split=[COMPLETED])
    jobs.after_submit[NAMES["training"]] = ("Running",)
    sleep = owner.owner.sleep

    def vanish(seconds):
        sleep(seconds)
        del jobs.statuses[NAMES["training"]]

    moving = Owner(connect=None, commit=owner.owner.commit, sleep=vanish, out=owner.owner.out)
    with pytest.raises(DriverRefused, match="is no longer in the workspace; ask the owner"):
        driver.train(jobs, owner.target, moving)
    jobs = FakeJobs(split=[COMPLETED], training=["Failed: see https://example.invalid"])
    with pytest.raises(DriverRefused, match="ended an unknown status"):
        driver.train(jobs, owner.target, owner.owner)
    out = capsys.readouterr().out
    assert "an unknown status" in out
    assert "example.invalid" not in out


def test_the_live_cluster_must_match_the_settings():
    settings = load_settings(SETTINGS)
    compute = settings.compute
    live = Cluster(
        compute.size.upper(),
        compute.min_instances,
        compute.max_instances,
        compute.idle_time_before_scale_down,
    )
    check_cluster(live, settings)
    wrong = Cluster("Standard_NC6s_v3", compute.min_instances, compute.max_instances + 1, 0)
    with pytest.raises(DriverRefused) as error:
        check_cluster(wrong, settings)
    message = str(error.value)
    assert f"cluster {compute.name} differs from the settings" in message
    assert "its size is not Standard_D8s_v3" in message
    assert f"its max_instances is not {compute.max_instances}" in message
    assert "its idle_time_before_scale_down is not" in message
    assert "min_instances" not in message


TAGS = {
    **LINEAGE.to_json(),
    "fingerprint": "1" * 64,
    "run_id": "repeat-1",
    "model_version": "repeat-1-" + "2" * 12,
    "model_sha256": "2" * 64,
    "transform_id": "3" * 64,
    "score_kind": "logit",
    "threshold": "0.5",
    "replay_plan_id": "4" * 64,
}


def test_evaluate_runs_the_one_test_and_registers_the_winner(owner, monkeypatch, capsys):
    read = []

    def tags(folder, lineage):
        read.append(((folder / "evaluation.json").read_text(encoding="utf-8"), lineage))
        return dict(TAGS)

    monkeypatch.setattr(driver, "model_tags", tags)
    jobs = FakeJobs(training=[COMPLETED])
    bundle = {f"bundle/{name}": f"checked {name}" for name in BUNDLE_FILES}
    jobs.outputs[(NAMES["evaluation"], "evaluation")] = {
        "evaluation.json": "{}",
        **bundle,
        "bundle/.amlignore": "model.pt\n",
        "bundle/notes.txt": "not part of the model",
    }
    driver.evaluate(jobs, owner.target, owner.owner)
    assert jobs.submitted == [NAMES["evaluation"]]
    assert read == [("{}", LINEAGE)]
    ((name, path, tags),) = jobs.registered
    assert (name, path.parts[-2:], tags) == (MODEL_NAME, ("checked", "bundle"), TAGS)
    assert jobs.uploads == [{name: f"checked {name}" for name in BUNDLE_FILES}], (
        "only the checked bundle files are uploaded, with no ignore file to drop any"
    )
    assert not path.exists(), "the downloaded copy is removed afterwards"
    assert f"model {MODEL_NAME} version 1: created" in capsys.readouterr().out
    driver.evaluate(jobs, owner.target, owner.owner)
    assert jobs.submitted == [NAMES["evaluation"]]
    assert len(jobs.registered) == 1
    assert f"model {MODEL_NAME} version 1: reused" in capsys.readouterr().out


@pytest.mark.parametrize("training", [None, ["Running"], ["Failed"]])
def test_evaluate_refuses_until_training_completed(owner, training):
    jobs = FakeJobs(**({} if training is None else {"training": training}))
    with pytest.raises(DriverRefused, match="has not completed; run train first"):
        driver.evaluate(jobs, owner.target, owner.owner)
    assert jobs.submitted == []


def test_evaluate_refuses_an_output_without_its_bundle_files(owner, monkeypatch):
    monkeypatch.setattr(driver, "model_tags", lambda folder, lineage: pytest.fail("not checked"))
    jobs = FakeJobs(training=[COMPLETED])
    jobs.outputs[(NAMES["evaluation"], "evaluation")] = {
        "evaluation.json": "{}",
        **{f"bundle/{name}": "x" for name in BUNDLE_FILES[1:]},
    }
    with pytest.raises(DriverRefused, match="does not hold its bundle's files; ask the owner"):
        driver.evaluate(jobs, owner.target, owner.owner)
    assert jobs.registered == []


@pytest.mark.parametrize(
    ("ending", "next_step"),
    [
        ("Failed", "run publish, which publishes its result if it stored one"),
        ("Canceled", "run publish, which publishes its result if it stored one"),
        ("NotResponding", "ask the owner"),
    ],
)
def test_a_failed_test_is_never_run_again(owner, monkeypatch, ending, next_step):
    monkeypatch.setattr(driver, "model_tags", lambda folder, lineage: pytest.fail("no download"))
    jobs = FakeJobs(training=[COMPLETED], evaluation=[ending])
    with pytest.raises(
        DriverRefused,
        match=f"ended {ending}: the test rows may have been read, so it is never run again;"
        f" {next_step}$",
    ):
        driver.evaluate(jobs, owner.target, owner.owner)
    assert jobs.submitted == []
    assert jobs.downloads == []
    assert jobs.registered == []


PUBLICATIONS = [job_names(LINEAGE, attempt)["publication"] for attempt in (1, 2)]


def _attempt(owner, attempt):
    """The target of publication attempt attempt, with its documents rendered."""
    for name, text in render(Target(LINEAGE, "cpu-d8s-v3", "../components", attempt)).items():
        (owner.owner.out / name).write_text(text, encoding="utf-8")
    return Target(LINEAGE, "cpu-d8s-v3", "", attempt)


def _stored_output(jobs, name):
    jobs.outputs[(name, "evaluation")] = {
        "evaluation.json": "{}",
        **{f"bundle/{file_name}": file_name for file_name in BUNDLE_FILES},
    }


@pytest.mark.parametrize("ended", ["Failed", "Canceled"])
def test_publish_registers_the_result_a_failed_test_stored(owner, monkeypatch, capsys, ended):
    monkeypatch.setattr(driver, "model_tags", lambda folder, lineage: dict(TAGS))
    jobs = FakeJobs(training=[COMPLETED], evaluation=[ended])
    _stored_output(jobs, PUBLICATIONS[0])
    driver.publish(jobs, owner.target, owner.owner)
    assert jobs.submitted == [PUBLICATIONS[0]]
    assert jobs.downloads == [(PUBLICATIONS[0], "evaluation")]
    assert [tags for _, _, tags in jobs.registered] == [TAGS]
    driver.publish(jobs, owner.target, owner.owner)
    assert jobs.submitted == [PUBLICATIONS[0]]
    assert len(jobs.registered) == 1
    out = capsys.readouterr().out
    assert f"{PUBLICATIONS[0]}: already submitted, so it is not submitted again" in out
    assert f"model {MODEL_NAME} version 1: reused" in out


@pytest.mark.parametrize(
    ("statuses", "tags", "message"),
    [
        (None, None, "was never submitted; run evaluate"),
        (["Running"], None, "is still Running; wait for it with run evaluate"),
        ([COMPLETED], None, "completed, so run evaluate registers its own output"),
        (["NotResponding"], None, "ended NotResponding; ask the owner"),
        (["Failed"], {"code_commit": "e" * 40}, f"from commit {'e' * 40}; check it out"),
    ],
)
def test_publish_refuses_unless_the_test_ended_failed_or_canceled(
    owner, monkeypatch, statuses, tags, message
):
    monkeypatch.setattr(driver, "model_tags", lambda folder, lineage: pytest.fail("no download"))
    jobs = FakeJobs(training=[COMPLETED])
    if statuses:
        jobs.add(NAMES["evaluation"], *statuses, tags={**LINEAGE.to_json(), **(tags or {})})
    with pytest.raises(DriverRefused, match=f"^{NAMES['evaluation']} .*{message}"):
        driver.publish(jobs, owner.target, owner.owner)
    assert (jobs.submitted, jobs.downloads, jobs.registered) == ([], [], [])


def test_publish_refuses_until_training_completed(owner):
    jobs = FakeJobs(training=["Running"], evaluation=["Failed"])
    with pytest.raises(DriverRefused, match="has not completed; run train first"):
        driver.publish(jobs, owner.target, owner.owner)
    assert jobs.submitted == []


@pytest.mark.parametrize(
    ("ending", "next_step"),
    [
        ("Failed", "its log says why, and once the cause is fixed, run publish --attempt 2"),
        ("Canceled", "its log says why, and once the cause is fixed, run publish --attempt 2"),
        ("NotResponding", "ask the owner"),
    ],
)
def test_a_failed_publication_names_the_next_attempt_only_if_it_may_run(
    owner, monkeypatch, ending, next_step
):
    monkeypatch.setattr(driver, "model_tags", lambda folder, lineage: pytest.fail("no download"))
    jobs = FakeJobs(training=[COMPLETED], evaluation=["Failed"])
    jobs.after_submit[PUBLICATIONS[0]] = ("Running", ending)
    with pytest.raises(DriverRefused, match=f"ended {ending}: it read no test rows; {next_step}$"):
        driver.publish(jobs, owner.target, owner.owner)
    assert (jobs.submitted, jobs.registered) == ([PUBLICATIONS[0]], [])


def test_publish_attempt_2_runs_after_attempt_1_ended_failed(owner, monkeypatch):
    monkeypatch.setattr(driver, "model_tags", lambda folder, lineage: dict(TAGS))
    jobs = FakeJobs(training=[COMPLETED], evaluation=["Failed"])
    jobs.add(PUBLICATIONS[0], "Failed")
    _stored_output(jobs, PUBLICATIONS[1])
    driver.publish(jobs, _attempt(owner, 2), owner.owner)
    assert jobs.submitted == [PUBLICATIONS[1]]
    assert jobs.downloads == [(PUBLICATIONS[1], "evaluation")]
    assert len(jobs.registered) == 1


@pytest.mark.parametrize(
    ("statuses", "message"),
    [
        (None, "was never submitted; run publish --attempt 1 first"),
        (["Running"], "is still Running; wait for it with run publish --attempt 1"),
        ([COMPLETED], "completed, so run publish --attempt 1 registers its output"),
        (["NotResponding"], "ended NotResponding; ask the owner"),
    ],
)
def test_publish_attempt_2_refuses_unless_attempt_1_ended_failed_or_canceled(
    owner, statuses, message
):
    jobs = FakeJobs(training=[COMPLETED], evaluation=["Failed"])
    if statuses:
        jobs.add(PUBLICATIONS[0], *statuses)
    with pytest.raises(DriverRefused, match=f"^{PUBLICATIONS[0]} {message}$"):
        driver.publish(jobs, _attempt(owner, 2), owner.owner)
    assert (jobs.submitted, jobs.registered) == ([], [])


def test_register_model_keeps_one_version_per_winner(capsys, tmp_path):
    jobs = FakeJobs()
    jobs.model_versions = [("1", {**TAGS, "fingerprint": "9" * 64})]
    assert register_model(jobs, TAGS, tmp_path) == "2"
    assert register_model(jobs, TAGS, tmp_path) == "2"
    assert len(jobs.registered) == 1
    name, path, tags = jobs.registered[0]
    assert (name, path, tags) == (MODEL_NAME, tmp_path, TAGS)
    out = capsys.readouterr().out
    assert "version 2: created" in out
    assert "version 2: reused" in out
    jobs.model_versions = [("7", {**TAGS, "threshold": "0.25"})]
    with pytest.raises(DriverRefused, match="has a version for this winner with other tags"):
        register_model(jobs, TAGS, tmp_path)


@pytest.mark.parametrize("other_first", [True, False], ids=["before-this-create", "after-it"])
def test_two_commands_registering_one_winner_at_once_stop_and_name_both_versions(
    owner, monkeypatch, capsys, other_first
):
    """Another `run publish` lists no version too, and its create lands next to this one's."""
    monkeypatch.setattr(driver, "model_tags", lambda folder, lineage: dict(TAGS))
    jobs = FakeJobs(training=[COMPLETED], evaluation=["Failed"])
    _stored_output(jobs, PUBLICATIONS[0])
    create = jobs.register_model

    def create_beside_the_other_command(name, path, tags, description):
        if other_first:
            jobs.model_versions.append(("1", dict(tags)))
        version = create(name, path, tags, description)
        if not other_first:
            jobs.model_versions.append(("2", dict(tags)))
        return version

    jobs.register_model = create_beside_the_other_command
    both = "has more than one version for this winner: 1 and 2; ask the owner which one to keep,"
    with pytest.raises(DriverRefused, match=both):
        driver.publish(jobs, owner.target, owner.owner)
    created = "2" if other_first else "1"
    assert f"model {MODEL_NAME} version {created}: created" in capsys.readouterr().out
    with pytest.raises(DriverRefused, match=both):
        driver.publish(jobs, owner.target, owner.owner)
    assert len(jobs.registered) == 1, "a later command neither creates a third nor picks one"
    # The owner keeps version 1 and archives version 2, which is then listed only on request.
    jobs.archived_models = [entry for entry in jobs.model_versions if entry[0] == "2"]
    jobs.model_versions = [entry for entry in jobs.model_versions if entry[0] != "2"]
    driver.publish(jobs, owner.target, owner.owner)
    assert len(jobs.registered) == 1
    assert f"model {MODEL_NAME} version 1: reused" in capsys.readouterr().out


def test_a_create_that_fails_after_storing_its_version_still_names_both(tmp_path):
    jobs = FakeJobs()
    stored = ["2"]

    def store_then_fail(name, path, tags, description):
        jobs.model_versions.extend((version, dict(tags)) for version in stored)
        raise RuntimeError("Azure ML stored the version, then failed")

    # Another command's version 1 isn't listed yet, and this one's version 2 is.
    jobs.register_model, jobs.unlisted_models = store_then_fail, [("1", dict(TAGS))]
    maybe = (
        r"^registering fraud-detection failed \(RuntimeError\), but it may have stored a version"
        " anyway, and Azure ML can list a version late, so wait a minute, then run again to check"
        " that this winner has one version$"
    )
    with pytest.raises(AzureCallFailed, match=maybe):
        register_model(jobs, TAGS, tmp_path)
    # Another command's version 1, then this one's version 2, both listed.
    jobs.model_versions, jobs.unlisted_models, stored[:] = [], [], ["1", "2"]
    with pytest.raises(DriverRefused, match="more than one version for this winner: 1 and 2;"):
        register_model(jobs, TAGS, tmp_path)

    def fail_then_fail_to_list(name, path, tags, description):
        jobs.models = _fail_to_list
        raise RuntimeError("Azure ML failed part way")

    jobs.model_versions, jobs.register_model = [], fail_then_fail_to_list
    could_not_check = (
        r"^registering fraud-detection failed \(RuntimeError\), and listing its versions again"
        " failed too, so run again to check that this winner has one version$"
    )
    with pytest.raises(AzureCallFailed, match=could_not_check):
        register_model(jobs, TAGS, tmp_path)


def test_a_create_says_so_when_listing_again_after_it_fails(capsys, tmp_path):
    jobs = FakeJobs()
    create = jobs.register_model

    def create_then_fail_to_list(name, path, tags, description):
        jobs.models = _fail_to_list
        return create(name, path, tags, description)

    jobs.register_model = create_then_fail_to_list
    unchecked = (
        r"^fraud-detection version 1 was created, but listing its versions again failed"
        r" \(ConnectionError\), so run again to check that this winner has one version$"
    )
    with pytest.raises(AzureCallFailed, match=unchecked):
        register_model(jobs, TAGS, tmp_path)
    assert "version 1: created" in capsys.readouterr().out


def _fail_to_list(name, view="active"):
    raise ConnectionError("the network went down")


@pytest.mark.parametrize("same_winner", [True, False], ids=["this-winner", "another-winner"])
def test_a_create_stops_when_a_version_given_out_before_it_is_not_listed_yet(
    capsys, tmp_path, same_winner
):
    """Azure ML numbers versions in order, so a gap before the new one is another command's."""
    jobs = FakeJobs()
    # Archived, so the list of every version shows it and it isn't a gap.
    jobs.archived_models = [("1", {**TAGS, "fingerprint": "9" * 64})]
    other = dict(TAGS) if same_winner else {**TAGS, "fingerprint": "8" * 64}
    create = jobs.register_model

    def create_after_another_command(name, path, tags, description):
        jobs.unlisted_models.append(("2", other))
        return create(name, path, tags, description)

    jobs.register_model = create_after_another_command
    late = (
        "^fraud-detection version 3 was created, but version 2 is not listed yet; another command"
        " made it, maybe for this winner too, so wait a minute, then run again$"
    )
    with pytest.raises(DriverRefused, match=late):
        register_model(jobs, TAGS, tmp_path)
    assert "version 3: created" in capsys.readouterr().out
    # A minute later Azure ML lists version 2, and the next command reads it.
    jobs.model_versions += jobs.unlisted_models
    jobs.register_model, jobs.unlisted_models = create, []
    if same_winner:
        with pytest.raises(DriverRefused, match="more than one version for this winner: 2 and 3;"):
            register_model(jobs, TAGS, tmp_path)
    else:
        assert register_model(jobs, TAGS, tmp_path) == "3"
    assert len(jobs.registered) == 1


def test_numbers_below_an_archived_version_typed_in_by_hand_are_not_a_gap(tmp_path):
    jobs = FakeJobs()
    jobs.model_versions = [("1", {**TAGS, "fingerprint": "9" * 64})]
    jobs.archived_models = [("20", {**TAGS, "fingerprint": "8" * 64})]
    assert register_model(jobs, TAGS, tmp_path) == "21"


@pytest.mark.parametrize("later", ["active", "archived"])
def test_a_version_listed_in_full_but_not_yet_as_active_or_archived_stops_the_driver(
    tmp_path, later
):
    """Another command's version 1 for this winner is in the list of every version first."""
    jobs = FakeJobs()
    jobs.pending_models = [("1", dict(TAGS))]
    late = (
        "^fraud-detection lists version 1 for this winner, but not as active or archived yet;"
        " wait a minute, then run again$"
    )
    with pytest.raises(DriverRefused, match=late):
        register_model(jobs, TAGS, tmp_path)
    assert jobs.registered == []
    # A minute later Azure ML lists it as active, and it's reused, or as archived, and left out.
    (jobs.model_versions if later == "active" else jobs.archived_models).extend(jobs.pending_models)
    jobs.pending_models = []
    assert register_model(jobs, TAGS, tmp_path) == ("1" if later == "active" else "2")
    # An active version is not reused while another for this winner is listed only in full.
    jobs.pending_models = [("3", dict(TAGS))]
    with pytest.raises(DriverRefused, match="lists version 3 for this winner, but not as active"):
        register_model(jobs, TAGS, tmp_path)


def _git(repo, *args):
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


def test_clean_commit_needs_src_and_components_to_match_head(tmp_path):
    repo = tmp_path / "repo"
    for folder in ("src", "components", "docs"):
        (repo / folder).mkdir(parents=True)
        (repo / folder / "a.txt").write_text("one\n", encoding="utf-8")
    _git(repo, "init", "-q")
    with pytest.raises(DriverRefused, match="Git could not report the commit"):
        clean_commit(repo)
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "first")
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()
    assert clean_commit(repo) == head
    (repo / "docs" / "a.txt").write_text("two\n", encoding="utf-8")
    assert clean_commit(repo) == head
    (repo / "components" / "new.yml").write_text("x\n", encoding="utf-8")
    with pytest.raises(DriverRefused, match="src/ or components/ has changes"):
        clean_commit(repo)
    (repo / "components" / "new.yml").unlink()
    (repo / "src" / "a.txt").write_text("two\n", encoding="utf-8")
    with pytest.raises(DriverRefused, match="src/ or components/ has changes"):
        clean_commit(repo)


def test_clean_commit_refuses_files_in_src_that_git_ignores(tmp_path):
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "a.py").write_text("one\n", encoding="utf-8")
    (repo / ".gitignore").write_text("*.csv\n*.swp\n__pycache__/\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "first")
    (repo / "src" / "__pycache__").mkdir()
    (repo / "src" / "__pycache__" / "a.cpython-312.pyc").write_bytes(b"\0")
    (repo / "out").mkdir()
    (repo / "out" / "creditcard.csv").write_text("Time\n", encoding="utf-8")
    assert clean_commit(repo)
    for name, exclude in [
        ("out/creditcard.csv", None),
        (".kaggle.json.swp", None),
        ("notes.txt", "notes.txt"),
    ]:
        (repo / "src" / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / "src" / name).write_text("synthetic\n", encoding="utf-8")
        if exclude:
            (repo / ".git" / "info").mkdir(exist_ok=True)
            (repo / ".git" / "info" / "exclude").write_text(exclude + "\n", encoding="utf-8")
        with pytest.raises(DriverRefused, match="src/ holds files that Git ignores"):
            clean_commit(repo)
        (repo / "src" / name).unlink()
    assert clean_commit(repo)


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux allows file names not in UTF-8")
def test_clean_commit_reads_file_names_that_are_not_utf8(tmp_path):
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "a.py").write_text("one\n", encoding="utf-8")
    (repo / ".gitignore").write_text("*.csv\n__pycache__/\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "first")
    (repo / "src" / "__pycache__").mkdir()
    (repo / "src" / "__pycache__" / os.fsdecode(b"\xff.pyc")).write_bytes(b"\0")
    assert clean_commit(repo)
    (repo / "src" / os.fsdecode(b"\xff.csv")).write_text("Time\n", encoding="utf-8")
    with pytest.raises(DriverRefused, match="src/ holds files that Git ignores"):
        clean_commit(repo)


@pytest.mark.parametrize(
    ("ignore_case", "refusal"),
    [("false", "src/ or components/ has changes"), ("true", "src/ holds files that Git ignores")],
)
def test_clean_commit_refuses_mixed_case_secrets_and_data_on_any_checkout(
    tmp_path, ignore_case, refusal
):
    # The upload matches src/.amlignore case-sensitively, so it takes these files (#82). A checkout
    # that ignores case, the default on macOS and Windows, ignores them; any other lists them as
    # new.
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "a.py").write_text("one\n", encoding="utf-8")
    (repo / ".gitignore").write_text("*.csv\n.env\nkaggle.json\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "config", "core.ignoreCase", ignore_case)
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "first")
    for name in ("KAGGLE.JSON", "Kaggle.json", ".ENV", "out/CREDITCARD.CSV"):
        (repo / "src" / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / "src" / name).write_text("synthetic\n", encoding="utf-8")
        with pytest.raises(DriverRefused, match=refusal):
            clean_commit(repo)
        (repo / "src" / name).unlink()
    assert clean_commit(repo)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows allows no line break in a file name")
def test_clean_commit_refuses_ignored_files_whose_path_holds_a_line_break(tmp_path):
    # The upload's rules don't match across a line break (#85). Below a folder whose name holds one
    # they match nothing, __pycache__ included, and an SDK that checks each file rather than
    # skipping a left-out folder, such as 1.35.2, takes __pycache__/odd<line break>dir/x.csv.
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "a.py").write_text("one\n", encoding="utf-8")
    (repo / ".gitignore").write_text(".env\nkaggle.json\n__pycache__/\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "first")
    # A backslash and an "n" in a name is no line break: Git writes it as \\n.
    for name in (
        "odd\\ndir/__pycache__/a.cpython-312.pyc",
        "__pycache__/odd\\nname.cpython-312.pyc",
    ):
        (repo / "src" / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / "src" / name).write_bytes(b"\0")
    assert clean_commit(repo)
    for name in (
        "odd\ndir/.env",
        "odd\ndir/__pycache__/kaggle.json",
        "odd\ndir/__pycache__/a.cpython-312.pyc",
        "fraud_detection/odd\nsub/__pycache__/a.cpython-312.pyc",
        "__pycache__/odd\ndir/kaggle.json",
        "__pycache__/odd\nname.cpython-312.pyc",
    ):
        (repo / "src" / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / "src" / name).write_text("synthetic\n", encoding="utf-8")
        with pytest.raises(DriverRefused, match="src/ holds files that Git ignores"):
            clean_commit(repo)
        (repo / "src" / name).unlink()
    assert clean_commit(repo)


@pytest.mark.skipif(sys.platform == "win32", reason="a link needs a privilege on Windows")
def test_clean_commit_refuses_a_link_in_a_pycache_folder(tmp_path):
    # Git lists a link as one ignored file and doesn't follow it. An SDK that follows links and
    # checks only the paths they lead to, such as 1.35.2, uploads what is outside the checkout.
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "id_ed25519").write_text("synthetic\n", encoding="utf-8")
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "a.py").write_text("one\n", encoding="utf-8")
    (repo / ".gitignore").write_text("__pycache__/\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "first")
    cache = repo / "src" / "__pycache__"
    cache.mkdir()
    # Git quotes these names, so they show the path is read back right.
    for name in ("a.cpython-312.pyc", "odd\tname.cpython-312.pyc", "caf\u00e9.cpython-312.pyc"):
        (cache / name).write_bytes(b"\0")
    assert clean_commit(repo)
    for name, target in (
        ("k", outside),
        ("b.cpython-312.pyc", outside / "id_ed25519"),
        ("odd\tdir", outside),
    ):
        (cache / name).symlink_to(target)
        with pytest.raises(DriverRefused, match="src/ holds files that Git ignores"):
            clean_commit(repo)
        (cache / name).unlink()
    assert clean_commit(repo)


@pytest.fixture
def pinned(monkeypatch):
    """Pin this file's data digest and split ID, as #26 will pin the real ones."""
    from fraud_detection.ingestion import source
    from fraud_detection.splitting import split

    monkeypatch.setattr(source, "KAGGLE_V3_SHA256", LINEAGE.data_sha256)
    monkeypatch.setattr(split, "FROZEN_SPLIT_ID", LINEAGE.split_id)
    return job_names(Lineage(LINEAGE.code_commit, driver.environment_sha256(), "c" * 64, "d" * 64))


def test_render_writes_the_documents_for_this_commit(tmp_path, capsys, pinned):
    out = tmp_path / "rendered"
    made = Owner(connect=None, commit=lambda: LINEAGE.code_commit, sleep=None, out=out)
    assert main(["render", "--settings", str(SETTINGS)], owner=made) == 0
    assert sorted(path.name for path in out.iterdir()) == [
        "evaluation.yml",
        "ingest.yml",
        "publication.yml",
        "split.yml",
        "training.yml",
    ]
    training = json.loads((out / "training.yml").read_text(encoding="utf-8").partition("\n")[2])
    assert training["tags"]["code_commit"] == LINEAGE.code_commit
    out_text = capsys.readouterr().out
    assert f"for commit {LINEAGE.code_commit}" in out_text
    assert f"training: job {training['name']}\n" in out_text
    assert f"publication: job {pinned['publication']}\n" in out_text


def test_render_refuses_a_dirty_tree_without_writing(tmp_path, capsys):
    def dirty():
        raise DriverRefused("src/ or components/ has changes; commit them, then run again")

    out = tmp_path / "rendered"
    made = Owner(connect=None, commit=dirty, sleep=None, out=out)
    assert main(["render", "--settings", str(SETTINGS)], owner=made) == 1
    assert not out.exists()
    assert "commit them, then run again" in capsys.readouterr().err


def test_a_failed_azure_call_exits_2_naming_only_its_step(monkeypatch, capsys):
    def fail(workflow, settings, private, owner, attempt=None):
        raise AzureCallFailed("reading the stored CSV failed (HttpResponseError)")

    monkeypatch.setattr(driver, "run_command", fail)
    made = Owner(connect=None, commit=None, sleep=None, out=None)
    argv = ["run", "prepare", "--settings", str(SETTINGS)]
    assert main(argv, owner=made) == 2
    assert capsys.readouterr().err == (
        "error: reading the stored CSV failed (HttpResponseError); details are hidden\n"
    )


def test_run_train_checks_the_cluster_then_trains_and_tests(
    tmp_path, monkeypatch, capsys, caplog, pinned
):
    monkeypatch.setattr(driver, "model_tags", lambda folder, lineage: {**TAGS, **lineage.to_json()})
    private = tmp_path / "private.toml"
    private.write_text(PRIVATE, encoding="utf-8")
    connected = []
    jobs = FakeJobs()
    jobs.outputs[(pinned["evaluation"], "evaluation")] = {
        "evaluation.json": "{}",
        **{f"bundle/{name}": name for name in BUNDLE_FILES},
    }

    def connect(config):
        connected.append(config.workspace_name)
        # What the Azure SDK does while it connects and downloads; neither may reach the screen.
        logging.getLogger("azure.ai.ml").warning("Downloading artifact https://example.invalid/x")
        warnings.warn("see https://example.invalid/y", UserWarning, stacklevel=1)
        return jobs

    made = Owner(
        connect=connect,
        commit=lambda: LINEAGE.code_commit,
        sleep=lambda seconds: None,
        out=tmp_path / "rendered",
    )
    argv = ["run", "train", "--settings", str(SETTINGS), "--private", str(private)]
    assert main(argv, owner=made) == 1
    assert "has not completed; run prepare first" in capsys.readouterr().err
    assert connected == ["mlw-synthetic-fraud-demo"]
    jobs.add(pinned["split"], COMPLETED)
    jobs.live = Cluster("Standard_D8s_v3", 0, 99, 0)
    assert main(argv, owner=made) == 1
    assert "differs from the settings" in capsys.readouterr().err
    assert jobs.submitted == []
    jobs.live = FakeJobs().live
    assert main(argv, owner=made) == 0
    assert jobs.submitted == [pinned["training"], pinned["evaluation"]]
    assert len(jobs.registered) == 1
    captured = capsys.readouterr()
    assert "subscription" not in captured.out
    assert "11111111" not in captured.out
    assert "example.invalid" not in captured.out + captured.err + caplog.text


def test_run_publish_takes_an_attempt_that_no_other_workflow_takes(
    tmp_path, monkeypatch, capsys, pinned
):
    monkeypatch.setattr(driver, "model_tags", lambda folder, lineage: {**TAGS, **lineage.to_json()})
    private = tmp_path / "private.toml"
    private.write_text(PRIVATE, encoding="utf-8")
    lineage = Lineage(LINEAGE.code_commit, driver.environment_sha256(), "c" * 64, "d" * 64)
    second = job_names(lineage, 2)["publication"]
    jobs = FakeJobs()
    for name, status in [
        (pinned["training"], COMPLETED),
        (pinned["evaluation"], "Failed"),
        (pinned["publication"], "Canceled"),
    ]:
        jobs.add(name, status, tags=lineage.to_json())
    jobs.outputs[(second, "evaluation")] = {
        "evaluation.json": "{}",
        **{f"bundle/{name}": name for name in BUNDLE_FILES},
    }
    out = tmp_path / "rendered"
    made = Owner(
        connect=lambda config: jobs,
        commit=lambda: LINEAGE.code_commit,
        sleep=lambda seconds: None,
        out=out,
    )
    argv = ["run", "evaluate", "--settings", str(SETTINGS), "--private", str(private)]
    assert main([*argv, "--attempt", "2"], owner=made) == 1
    assert "--attempt numbers a publication; use it only with run publish" in (
        capsys.readouterr().err
    )
    argv[1] = "publish"
    assert main([*argv, "--attempt", "0"], owner=made) == 1
    assert "the publication attempt must be a whole number from 1" in capsys.readouterr().err
    assert jobs.submitted == []
    assert main([*argv, "--attempt", "2"], owner=made) == 0
    assert jobs.submitted == [second]
    assert len(jobs.registered) == 1
    assert second in (out / "publication.yml").read_text(encoding="utf-8")


# The real adapter, with fake azure-ai-ml modules in place of the SDK.


class NotFound(Exception):
    pass


@pytest.fixture
def sdk(monkeypatch):
    state = SimpleNamespace(loaded=None, models=[], missing=False)

    def load_job(source):
        state.loaded = source
        return SimpleNamespace(name=Path(source).stem)

    class Model:
        def __init__(self, **fields):
            self.__dict__.update(fields)

    modules = {
        "azure": {},
        "azure.ai": {},
        "azure.ai.ml": {"load_job": load_job},
        "azure.ai.ml.constants": {
            "AssetTypes": SimpleNamespace(CUSTOM_MODEL="custom_model"),
            "ListViewType": SimpleNamespace(
                ACTIVE_ONLY="ActiveOnly", ALL="All", ARCHIVED_ONLY="ArchivedOnly"
            ),
        },
        "azure.ai.ml.entities": {"Model": Model},
        "azure.core": {},
        "azure.core.exceptions": {"ResourceNotFoundError": NotFound},
    }
    for name, attributes in modules.items():
        module = types.ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    return state


class FakeJobOps:
    def __init__(self):
        self.created, self.downloaded = [], []
        self.rename = None

    def get(self, name):
        if name == "missing":
            raise NotFound
        if name == "broken":
            raise RuntimeError("service unavailable")
        return SimpleNamespace(status="Running", tags=None)

    def create_or_update(self, job):
        self.created.append(job.name)
        _print_as_the_sdk_does()
        return SimpleNamespace(name=self.rename or job.name)

    def list(self, parent_job_name):
        return [SimpleNamespace(display_name="select_setup", status="Failed")]

    def download(self, name, output_name, download_path):
        self.downloaded.append((name, output_name, download_path))
        _print_as_the_sdk_does()


def _print_as_the_sdk_does():
    """azure-ai-ml 1.36.0's uploader prints a colour reset to stderr, even with progress off."""
    print("\x1b[39m\n", file=sys.stderr)
    print("https://example.invalid/progress")


class FakeModelOps:
    def __init__(self, missing=False):
        self.missing = missing
        self.created, self.views = [], []

    def list(self, name, list_view_type):
        if self.missing:
            raise NotFound
        self.views.append(str(list_view_type))
        return [SimpleNamespace(version=3, tags={"fingerprint": "1"})]

    def create_or_update(self, model):
        self.created.append(model)
        _print_as_the_sdk_does()
        return SimpleNamespace(version=4)


def test_the_adapter_reads_jobs_and_treats_only_not_found_as_absent(sdk, tmp_path, capsys):
    client = SimpleNamespace(jobs=FakeJobOps(), models=FakeModelOps())
    jobs = AzureMLJobs(client, credential=None)
    assert jobs.get("missing") is None
    assert jobs.get("fraud-train-x") == JobInfo("Running", {})
    with pytest.raises(RuntimeError):
        jobs.get("broken")
    assert jobs.nodes("fraud-train-x") == [("select_setup", "Failed")]
    assert jobs.download("fraud-test-x", "evaluation", tmp_path) == (
        tmp_path / "named-outputs" / "evaluation"
    )
    assert client.jobs.downloaded == [("fraud-test-x", "evaluation", str(tmp_path))]
    assert jobs.models(MODEL_NAME) == [("3", {"fingerprint": "1"})]
    assert jobs.models(MODEL_NAME, view="all") == [("3", {"fingerprint": "1"})]
    assert jobs.models(MODEL_NAME, view="archived") == [("3", {"fingerprint": "1"})]
    assert client.models.views == ["ActiveOnly", "All", "ArchivedOnly"]
    assert AzureMLJobs(SimpleNamespace(models=FakeModelOps(missing=True)), None).models("m") == []
    assert jobs.register_model(MODEL_NAME, tmp_path / "bundle", {"a": "b"}, "words") == "4"
    model = client.models.created[0]
    assert (model.name, model.path, model.type, model.tags) == (
        MODEL_NAME,
        str(tmp_path / "bundle"),
        "custom_model",
        {"a": "b"},
    )
    assert capsys.readouterr() == ("", ""), "what the SDK prints itself never reaches the screen"


def test_the_adapter_submits_only_the_named_document(sdk, tmp_path, capsys):
    client = SimpleNamespace(jobs=FakeJobOps())
    jobs = AzureMLJobs(client, credential=None)
    jobs.submit(tmp_path / "fraud-train-x.yml", "fraud-train-x")
    assert client.jobs.created == ["fraud-train-x"]
    assert capsys.readouterr() == ("", "")
    with pytest.raises(DriverRefused, match="the rendered document is not job other"):
        jobs.submit(tmp_path / "fraud-train-x.yml", "other")
    client.jobs.rename = "fraud-train-x-renamed"
    with pytest.raises(DriverRefused, match="named the job differently"):
        jobs.submit(tmp_path / "fraud-train-x.yml", "fraud-train-x")
