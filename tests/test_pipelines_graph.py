import copy
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from fraud_detection.pipelines import graph
from fraud_detection.pipelines.__main__ import build_parser
from fraud_detection.pipelines.graph import (
    STORE,
    GraphRefused,
    Target,
    check_isolation,
    documents,
    environment_sha256,
    job_names,
    node_name,
    render,
    split_paths,
    store_paths,
)
from fraud_detection.pipelines.plan import PRETRAINED_RUN, RUN_IDS, planned, stage_runs
from fraud_detection.pipelines.runs import Lineage
from fraud_detection.pipelines.select import STAGE_NEEDS, STEPS
from fraud_detection.pipelines.tracking import JOB_ENVIRONMENT
from fraud_detection.workspace.config import RENDER_DIR

ROOT = Path(__file__).resolve().parents[1]
JOB_COMPONENTS = ("train", "select", "evaluate", "publish")
SPLIT_ID = "d" * 64
LINEAGE = Lineage("a" * 40, "b" * 64, "c" * 64, SPLIT_ID)
TARGET = Target(LINEAGE, "cpu-d8s-v3", "../../../components")
TEST_PATH = split_paths(SPLIT_ID)["test"]
_OPTIONAL = re.compile(r"\$\[\[(.*?)\]\]")
_PLACEHOLDER = re.compile(r"\$\{\{(inputs|outputs)\.(\w+)\}\}")


@pytest.fixture(scope="module")
def docs():
    return documents(TARGET)


def _component(read_component_yaml, name):
    return read_component_yaml(ROOT / "components" / name / "component.yml")


def _argv(command, keep_optional=True):
    """The component's command line as the job would run it, with every placeholder filled."""
    command = _OPTIONAL.sub(r"\1" if keep_optional else "", command)
    filled = _PLACEHOLDER.sub(lambda match: f"/mnt/{match.group(2)}", command)
    return shlex.split(filled)


@pytest.mark.parametrize("name", JOB_COMPONENTS)
def test_job_components_match_the_command_line(read_component_yaml, name):
    component = _component(read_component_yaml, name)
    command = component["command"]
    assert component["is_deterministic"] == "false"
    assert component["code"] == "../../src"
    assert component["environment"]["image"] == graph.JOB_IMAGE
    conda = (ROOT / "components" / name / component["environment"]["conda_file"]).resolve()
    assert conda == graph.ENVIRONMENT_FILE
    used = {match.group(2) for match in _PLACEHOLDER.finditer(command)}
    assert used == set(component["inputs"]) | set(component["outputs"])
    for keep in (True, False):
        argv = _argv(command, keep_optional=keep)
        assert argv[:3] == ["python", "-m", "fraud_detection.pipelines"]
        if name == "train":
            argv[argv.index("--run-id") + 1] = RUN_IDS[0]
        if name == "select":
            argv[argv.index("--step") + 1] = "setup"
        build_parser().parse_args(argv[3:])
    optional = {key for key, spec in component["inputs"].items() if spec.get("optional") == "true"}
    in_brackets = {
        match.group(2)
        for part in _OPTIONAL.findall(command)
        for match in _PLACEHOLDER.finditer(part)
    }
    assert optional == in_brackets


def test_select_takes_every_run_of_the_largest_stage_in_plan_order(read_component_yaml):
    component = _component(read_component_yaml, "select")
    runs = [key for key in component["inputs"] if key.startswith("run_")]
    assert runs == [f"run_{number:02d}" for number in range(1, 13)]
    order = [int(n) for n in re.findall(r"inputs\.run_(\d\d)", component["command"])]
    assert order == list(range(1, 13))
    assert max(len(stage_runs(stage)) for stage in ("screen", "compare", "search", "repeat")) == 12


def test_only_the_evaluate_component_takes_test_and_mounts_it_read_only(read_component_yaml):
    for name in JOB_COMPONENTS:
        inputs = _component(read_component_yaml, name)["inputs"]
        assert ("test" in inputs) is (name == "evaluate")
    evaluate = _component(read_component_yaml, "evaluate")
    assert evaluate["inputs"]["test"]["mode"] == "ro_mount"
    assert evaluate["outputs"]["claims"]["mode"] == "rw_mount"
    publish = _component(read_component_yaml, "publish")
    assert publish["inputs"]["claims"]["mode"] == "ro_mount"
    assert set(publish["outputs"]) == {"evaluation"}


def _pip_lines(path):
    """The pip entries of a conda file, each as the string YAML reads.

    CI has no PyYAML, so the pip list must come last, with each entry on its own `      - ` line,
    double-quoted or a plain scalar that YAML can't read as a mapping or a comment. For example,
    unquoted `--only-binary=:all:` ends in a colon, so YAML reads it as the mapping
    `{"--only-binary=:all": None}` and conda gets no pip option. And a line without its `- `
    joins the entry above it.
    """
    text = path.read_text(encoding="utf-8")
    entries = []
    for line in text.split("\n  - pip:\n", 1)[1].splitlines():
        match = re.fullmatch(r"      - (\S.*)", line)
        assert match, line
        entry = match[1]
        if entry.startswith('"'):
            assert entry.endswith('"'), entry
            entry = entry[1:-1]
            assert not set('"\\') & set(entry), entry
        else:
            assert not entry.endswith(":"), entry
            assert ": " not in entry, entry
            assert " #" not in entry, entry
        entries.append(entry)
    return entries


ENVIRONMENTS = {
    "train": (
        graph.ENVIRONMENT_FILE,
        ("numpy==2.5.5 ", "mlflow-skinny==3.18.0 ", "azureml-mlflow==1.62.0.post7 "),
    ),
    "serve": (
        graph.SERVE_ENVIRONMENT_FILE,
        ("numpy==2.5.5 ", "azureml-inference-server-http==1.6.1 "),
    ),
}


@pytest.mark.parametrize(("path", "pins"), ENVIRONMENTS.values(), ids=list(ENVIRONMENTS))
def test_each_environment_pins_every_package_with_its_hash(path, pins):
    text = path.read_text(encoding="utf-8")
    assert re.search(r"^\s+- python=3\.12$", text, re.MULTILINE)
    lines = _pip_lines(path)
    assert lines[:2] == ["--require-hashes", "--only-binary=:all:"]
    pinned = re.compile(r"[a-z0-9][a-z0-9._-]*==[A-Za-z0-9.+]+( --hash=sha256:[0-9a-f]{64})+")
    torch = re.compile(
        r"torch @ https://download\.pytorch\.org/whl/cpu/torch-2\.15\.0%2Bcpu-cp312-cp312-"
        r"manylinux_2_28_x86_64\.whl --hash=sha256:[0-9a-f]{64}"
    )
    for line in lines[2:]:
        assert pinned.fullmatch(line) or torch.fullmatch(line), line
    names = [re.split(r"==| @ ", line)[0] for line in lines[2:]]
    assert len(names) == len(set(names))
    for pin in pins:
        assert any(line.startswith(pin) for line in lines), pin
    assert sum(1 for line in lines if line.startswith("torch @ ")) == 1
    assert "index-url" not in text
    assert "find-links" not in text


def test_the_endpoint_runs_the_model_on_the_numpy_and_torch_that_trained_it():
    train, serve = _pip_lines(graph.ENVIRONMENT_FILE), _pip_lines(graph.SERVE_ENVIRONMENT_FILE)
    for prefix in ("numpy==", "torch @ "):
        same = [line for line in serve if line.startswith(prefix)]
        assert same == [line for line in train if line.startswith(prefix)], prefix
        assert len(same) == 1


def test_the_environment_digest_covers_the_image_and_the_conda_file(tmp_path):
    copy_ = tmp_path / "environment.yml"
    copy_.write_bytes(graph.ENVIRONMENT_FILE.read_bytes())
    digest = environment_sha256(copy_)
    assert digest == environment_sha256()
    assert environment_sha256(copy_, image=graph.JOB_IMAGE + "x") != digest
    copy_.write_bytes(copy_.read_bytes() + b"\n")
    assert environment_sha256(copy_) != digest


def _strings(value):
    return list(graph._strings(value))


def test_the_training_document_binds_no_test_claims_or_raw_data(docs):
    training = docs["training"]
    text = json.dumps(training)
    assert "/test/" not in text
    assert store_paths(LINEAGE)["claims"] not in text
    assert "creditcardfraud" not in text
    assert set(training["inputs"]) == {"manifest", "train", "validation"}
    for role, spec in training["inputs"].items():
        assert spec == {
            "type": "uri_folder",
            "path": split_paths(SPLIT_ID)[role],
            "mode": "ro_mount",
        }


def test_only_the_evaluation_document_binds_the_test_folder(docs):
    holders = [kind for kind, doc in docs.items() if TEST_PATH in _strings(doc)]
    # The split job writes test; only the evaluation reads it.
    assert holders == ["split", "evaluation"]
    assert docs["split"]["outputs"]["test"]["mode"] == "upload"
    assert docs["evaluation"]["inputs"]["test"] == {
        "type": "uri_folder",
        "path": TEST_PATH,
        "mode": "ro_mount",
    }
    assert docs["evaluation"]["outputs"]["claims"] == {
        "type": "uri_folder",
        "path": f"{STORE}/test-claims/{SPLIT_ID}/",
        "mode": "rw_mount",
    }


def _ro(path):
    return {"type": "uri_folder", "path": path, "mode": "ro_mount"}


def test_the_publication_reads_the_stored_result_but_no_test_and_writes_its_own_folder(docs):
    publication = docs["publication"]
    splits = split_paths(SPLIT_ID)
    assert publication["inputs"] == {
        "frozen": _ro(f"{STORE}/frozen/{SPLIT_ID}/"),
        "manifest": _ro(splits["manifest"]),
        "train": _ro(splits["train"]),
        "validation": _ro(splits["validation"]),
        "claims": _ro(f"{STORE}/test-claims/{SPLIT_ID}/"),
    }
    assert publication["outputs"] == {
        "evaluation": {
            "type": "uri_folder",
            "path": f"{STORE}/publication/{SPLIT_ID}/1/",
            "mode": "upload",
        }
    }
    node = publication["jobs"]["publish"]
    assert node["component"] == "file:../../../components/publish/component.yml"
    assert node["inputs"]["claims"] == "${{parent.inputs.claims}}"
    assert node["outputs"] == {"evaluation": "${{parent.outputs.evaluation}}"}
    assert node["environment_variables"] == JOB_ENVIRONMENT


def test_each_publication_attempt_has_its_own_job_and_folder(docs):
    second = Target(LINEAGE, "cpu-d8s-v3", "../../../components", attempt=2)
    publication = documents(second)["publication"]
    assert publication["name"] == "fraud-publish-dddddddddddd-2"
    assert publication["outputs"]["evaluation"]["path"] == f"{STORE}/publication/{SPLIT_ID}/2/"
    assert f"{STORE}/publication/{SPLIT_ID}/1/" not in _strings(publication)
    with pytest.raises(GraphRefused, match="binds azureml://"):
        check_isolation("publication", publication, TARGET)
    for kind in ("ingest", "split", "training", "evaluation"):
        assert documents(second)[kind] == docs[kind]


@pytest.mark.parametrize("attempt", [0, -1, True, 1.0, "2"])
def test_a_publication_attempt_is_a_whole_number_from_1(attempt):
    with pytest.raises(GraphRefused, match="whole number from 1"):
        Target(LINEAGE, "cpu-d8s-v3", "../../../components", attempt=attempt)


@pytest.mark.parametrize(
    ("kind", "change", "message"),
    [
        (
            "training",
            lambda d: d["inputs"].__setitem__(
                "test", {"type": "uri_folder", "path": TEST_PATH, "mode": "ro_mount"}
            ),
            "binds azureml://",
        ),
        (
            "training",
            lambda d: d["inputs"]["train"].__setitem__("path", f"{STORE}/splits/{SPLIT_ID}/"),
            "binds azureml://",
        ),
        (
            "training",
            lambda d: d["jobs"]["select_freeze"]["inputs"].__setitem__(
                "data", "azureml:creditcardfraud:1"
            ),
            "binds azureml:creditcardfraud:1",
        ),
        (
            "training",
            lambda d: d["jobs"]["select_setup"]["inputs"].__setitem__(
                "previous", "${{parent.inputs.test}}"
            ),
            "doesn't declare",
        ),
        (
            "training",
            lambda d: d["jobs"]["search_1_01"]["inputs"].__setitem__(
                "selection", "${{parent.jobs.select_nothing.outputs.selection}}"
            ),
            "doesn't declare",
        ),
        (
            "evaluation",
            lambda d: d["inputs"]["test"].__setitem__("mode", "download"),
            "read-only",
        ),
        (
            "evaluation",
            lambda d: d["outputs"]["claims"].__setitem__("mode", "upload"),
            "read-write",
        ),
        (
            "evaluation",
            lambda d: d["outputs"]["claims"].__setitem__("path", f"{STORE}/test-claims/other/"),
            "binds azureml://",
        ),
        (
            "publication",
            lambda d: d["inputs"].__setitem__("test", _ro(TEST_PATH)),
            "publication declares a test input",
        ),
        (
            "publication",
            lambda d: d["inputs"]["claims"].__setitem__("mode", "rw_mount"),
            "publication must mount the claims folder read-only, as an input",
        ),
        (
            "publication",
            lambda d: d["outputs"].__setitem__("claims", d["inputs"].pop("claims")),
            "publication must mount the claims folder read-only, as an input",
        ),
        (
            "publication",
            lambda d: d["jobs"]["publish"].__setitem__(
                "outputs", {"claims": {**d["inputs"]["claims"], "mode": "rw_mount"}}
            ),
            "publication binds the claims folder more than once",
        ),
        (
            "evaluation",
            lambda d: d["jobs"]["evaluate"]["inputs"].__setitem__(
                "test", {**d["inputs"]["test"], "mode": "rw_mount"}
            ),
            "evaluation binds the test folder more than once",
        ),
        (
            "publication",
            lambda d: d["outputs"]["evaluation"].__setitem__(
                "path", f"{STORE}/evaluation/{SPLIT_ID}/"
            ),
            "binds azureml://",
        ),
        (
            "ingest",
            lambda d: d["jobs"]["ingest"].__setitem__("compute", "azureml:gpu-cluster"),
            "binds azureml:gpu-cluster",
        ),
    ],
)
def test_check_isolation_refuses_a_document_that_reaches_too_far(docs, kind, change, message):
    document = copy.deepcopy(docs[kind])
    change(document)
    with pytest.raises(GraphRefused, match=re.escape(message)):
        check_isolation(kind, document, TARGET)


def test_the_training_document_holds_the_34_runs_and_four_steps_within_limits(docs):
    training = docs["training"]
    jobs = training["jobs"]
    assert len(jobs) == 34 + 4
    assert {node_name(run_id) for run_id in RUN_IDS} | {f"select_{s}" for s in STEPS} == set(jobs)
    assert training["settings"] == {
        "default_compute": "azureml:cpu-d8s-v3",
        "continue_on_step_failure": False,
        "force_rerun": True,
    }
    for name, node in jobs.items():
        component = "select" if name.startswith("select_") else "train"
        assert node["component"] == f"file:../../../components/{component}/component.yml"
        assert node["compute"] == "azureml:cpu-d8s-v3"
        assert node["resources"] == {"instance_count": 1}
        assert node["limits"] == {"timeout": 3600}
        assert node["environment_variables"] == JOB_ENVIRONMENT
        assert node["inputs"]["code_commit"] == LINEAGE.code_commit
        assert node["inputs"]["environment_sha256"] == LINEAGE.environment_sha256


def test_every_document_has_its_fixed_name_and_lineage_tags(docs):
    names = job_names(LINEAGE)
    assert names == {
        "ingest": "fraud-ingest-cccccccccccc",
        "split": "fraud-split-dddddddddddd",
        "training": "fraud-train-dddddddddddd",
        "evaluation": "fraud-test-dddddddddddd",
        "publication": "fraud-publish-dddddddddddd-1",
    }
    for kind, document in docs.items():
        assert document["name"] == names[kind]
        assert document["tags"] == graph.job_tags(LINEAGE, kind)
        assert document["settings"]["force_rerun"] is True
        for node in document["jobs"].values():
            assert node["limits"] == {"timeout": 3600}
            assert node["tags"] == document["tags"]
    for kind in ("training", "evaluation", "publication"):
        assert docs[kind]["tags"] == LINEAGE.to_json()


@pytest.mark.parametrize(("kind", "folder"), [("ingest", "data"), ("split", "split")])
def test_a_preparation_job_names_the_digest_of_its_own_environment(
    docs, read_component_yaml, kind, folder
):
    environment = _component(read_component_yaml, folder)["environment"]
    assert environment == {"image": graph.JOB_IMAGE, "conda_file": "environment.yml"}
    tags = docs[kind]["tags"]
    own = environment_sha256(ROOT / "components" / folder / "environment.yml")
    assert tags == {**LINEAGE.to_json(), "environment_sha256": own}
    assert own != environment_sha256()


def test_each_stage_waits_for_its_selection_and_shares_one_pretrained_encoder(docs):
    jobs = docs["training"]["jobs"]
    pretrained = f"${{{{parent.jobs.{node_name(PRETRAINED_RUN)}.outputs.run}}}}"
    for run_id in RUN_IDS:
        inputs = jobs[node_name(run_id)]["inputs"]
        assert inputs["run_id"] == run_id
        stage = planned(run_id).stage
        need = STAGE_NEEDS.get(stage)
        expected = None if need is None else f"${{{{parent.jobs.select_{need}.outputs.selection}}}}"
        assert inputs.get("selection") == expected
        binds = stage in ("search", "repeat") or run_id == "compare-encoder_classifier"
        assert (inputs.get("pretrained") == pretrained) is binds
        assert "pretrained" in inputs or not binds
    for index, step in enumerate(STEPS):
        inputs = jobs[f"select_{step}"]["inputs"]
        assert inputs["step"] == step
        runs = [key for key in inputs if key.startswith("run_")]
        stage = {"setup": "screen", "finalists": "compare", "configs": "search", "freeze": "repeat"}
        expected = [node_name(run.run_id) for run in stage_runs(stage[step])]
        assert [inputs[key].split(".")[2] for key in runs] == expected
        if index == 0:
            assert "previous" not in inputs
        else:
            previous = STEPS[index - 1]
            assert inputs["previous"] == f"${{{{parent.jobs.select_{previous}.outputs.selection}}}}"
    assert jobs["select_freeze"]["outputs"] == {"selection": "${{parent.outputs.frozen}}"}
    assert docs["training"]["outputs"]["frozen"]["path"] == f"{STORE}/frozen/{SPLIT_ID}/"


def test_rendered_files_are_json_and_hold_no_private_values():
    files = render(TARGET)
    assert sorted(files) == [
        "evaluation.yml",
        "ingest.yml",
        "publication.yml",
        "split.yml",
        "training.yml",
    ]
    for text in files.values():
        header, _, body = text.partition("\n")
        assert header.startswith("# Generated by python -m fraud_detection.pipelines render")
        json.loads(body)
        assert "subscriptions" not in body.lower()
        assert not re.search(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", body)


def _sdk_repo(tmp_path, monkeypatch):
    """The rendered documents in a new git repository, where the Azure ML SDK reads them.

    The SDK only reads local files inside the git repository that holds the spec, so this copies
    components/ and src/ into a new repository and renders where `render` writes for real."""
    monkeypatch.delenv("AZUREML_ALLOW_EXTERNAL_ARTIFACT_PATHS", raising=False)
    repo = tmp_path / "repo"
    shutil.copytree(ROOT / "components", repo / "components")
    shutil.copytree(ROOT / "src", repo / "src", ignore=shutil.ignore_patterns("__pycache__"))
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    out = repo / RENDER_DIR / "pipelines"
    out.mkdir(parents=True)
    for name, text in render(TARGET).items():
        (out / name).write_text(text, encoding="utf-8")
    return out


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_rendered_documents_load_with_the_azure_ml_sdk(tmp_path, monkeypatch):
    """Run once locally with `--with azure-ai-ml`; CI has no Azure SDK, so it skips there."""
    ml = pytest.importorskip("azure.ai.ml")
    out = _sdk_repo(tmp_path, monkeypatch)
    names = job_names(LINEAGE)
    for kind in names:
        job = ml.load_job(source=out / f"{kind}.yml")
        assert job.name == names[kind]
        assert job.settings.force_rerun is True
        assert job.settings.continue_on_step_failure is False
    training = ml.load_job(source=out / "training.yml")
    assert len(training.jobs) == 38
    node = training.jobs["search_1_01"]
    assert node.limits.timeout == 3600
    assert node.resources.instance_count == 1
    assert node.component.is_deterministic is False
    assert node.tags == LINEAGE.to_json()
    evaluation = ml.load_job(source=out / "evaluation.yml")
    assert evaluation.inputs["test"].mode == "ro_mount"
    assert evaluation.outputs["claims"].mode == "rw_mount"
    publication = ml.load_job(source=out / "publication.yml")
    assert publication.inputs["claims"].mode == "ro_mount"
    assert "test" not in publication.inputs


_LOAD = """
import contextlib, sys
from azure.ai.ml import load_job
from fraud_detection.pipelines.driver import quiet_sdk
with quiet_sdk() if sys.argv[2] == "quiet" else contextlib.nullcontext():
    load_job(source=sys.argv[1])
"""


def test_the_driver_keeps_the_azure_ml_sdk_notices_off_the_screen(tmp_path, monkeypatch):
    """The SDK logs its notices, with links, once per process, so each load is a new process."""
    pytest.importorskip("azure.ai.ml")
    document = _sdk_repo(tmp_path, monkeypatch) / "evaluation.yml"
    environment = {**os.environ, "PYTHONPATH": str(ROOT / "src")}

    def load(mode):
        done = subprocess.run(
            [sys.executable, "-c", _LOAD, str(document), mode],
            capture_output=True,
            text=True,
            check=True,
            cwd=tmp_path,
            env=environment,
            timeout=300,
        )
        return done.stdout + done.stderr

    assert "https://" in load("loud")
    assert load("quiet") == ""
