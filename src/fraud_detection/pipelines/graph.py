"""The four Azure ML workflows as pipeline job documents (#25).

1. Preparation, two jobs with a registration between them: `fraud-ingest-<data12>` gets and
   checks `creditcard.csv`; the driver then registers it as `creditcardfraud` version 1; and
   `fraud-split-<split12>` cuts the registered file into the pinned split.
2. Training, `fraud-train-<split12>`: the 34 planned runs and the four selection steps.
3. Evaluation, `fraud-test-<split12>`: the one test of the frozen winner. The driver then
   registers it.
4. Publication, `fraud-publish-<split12>-<attempt>`: only when the evaluation job stored its
   result and then failed, it publishes that stored result without a test input (#78). The driver
   then registers it. Attempt 1 is the first; the owner starts attempt 2 only if attempt 1 failed.

`<data12>` and `<split12>` are the first 12 characters of the pinned data digest and split ID, so
each pinned split has exactly one job of each kind, and one per publication attempt. For example,
the training job of split `3f2a…` is always `fraud-train-3f2a…`, and the driver never submits a
second one.

Every job's output goes to a fixed datastore folder named by the pins, so the next workflow binds it
by address: the split's four folders, the frozen winner, the claim ledger, the evaluation and each
publication attempt. Only the evaluation document binds the test folder, and `check_isolation`
refuses a document that binds anything it shouldn't.

The documents are JSON, which Azure ML reads as YAML (D-11), and name no subscription or workspace.
"""

import hashlib
import json
import os
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fraud_detection.ingestion.registration import DATASTORE
from fraud_detection.ingestion.source import ASSET_NAME, ASSET_VERSION
from fraud_detection.pipelines.plan import (
    MAX_RUN_MINUTES,
    PRETRAINED_MODEL,
    PRETRAINED_RUN,
    stage_runs,
)
from fraud_detection.pipelines.runs import Lineage
from fraud_detection.pipelines.select import MAX_STEP_RUNS, STAGE_NEEDS, STEP_STAGE, STEPS
from fraud_detection.pipelines.tracking import JOB_ENVIRONMENT

ROOT = Path(__file__).resolve().parents[3]
COMPONENTS = ROOT / "components"
# The folder of each workflow's components, under components/.
COMPONENT_FOLDERS = {
    "ingest": "data",
    "split": "split",
    "train": "train",
    "select": "select",
    "evaluate": "evaluate",
    "publish": "publish",
}
ENVIRONMENT_FILE = COMPONENTS / "train" / "environment.yml"
# The online deployment's environment (#81): the inference server, and numpy and torch as training.
SERVE_ENVIRONMENT_FILE = COMPONENTS / "serve" / "environment.yml"
JOB_IMAGE = "mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu22.04:20261209.v2"
PIPELINE_SCHEMA = "https://azuremlschemas.azureedge.net/latest/pipelineJob.schema.json"
EXPERIMENT = "fraud-detection"
STORE = f"azureml://datastores/{DATASTORE}/paths/fraud-detection"
SPLIT_ROLES = ("train", "validation", "test", "manifest")
TRAINING_INPUTS = ("manifest", "train", "validation")
NODE_TIMEOUT_SECONDS = MAX_RUN_MINUTES * 60
DOCUMENTS = ("ingest", "split", "training", "evaluation", "publication")
_BINDING = re.compile(r"\$\{\{parent\.(inputs|outputs|jobs)\.([A-Za-z0-9_.]+)\}\}")


class GraphRefused(ValueError):
    """A document would break the workflow's isolation, or can't be built."""


def environment_sha256(conda_file: Path = ENVIRONMENT_FILE, image: str = JOB_IMAGE) -> str:
    """The digest of the job environment: its image and its conda file's bytes."""
    digest = hashlib.sha256(image.encode("ascii") + b"\n")
    digest.update(Path(conda_file).read_bytes())
    return digest.hexdigest()


def job_tags(lineage: Lineage, kind: str) -> dict[str, str]:
    """The lineage tags of a job or node; kind is its document or component, for example `split`.

    The ingest and split jobs run in their own environments, so their `environment_sha256` is the
    digest of `components/data/environment.yml` or `components/split/environment.yml`. The others
    run in the training environment that the lineage names.
    """
    tags = lineage.to_json()
    if kind in ("ingest", "split"):
        conda_file = COMPONENTS / COMPONENT_FOLDERS[kind] / "environment.yml"
        tags["environment_sha256"] = environment_sha256(conda_file)
    return tags


@dataclass(frozen=True)
class Target:
    """What the documents are built for.

    `components` is the components folder as the document's own folder sees it, for example
    `../../../components` for documents under `.azureml/rendered/pipelines/`. `attempt` is the
    publication attempt the publication document is for; the other documents don't use it.
    """

    lineage: Lineage
    compute: str
    components: str
    attempt: int = 1

    def __post_init__(self) -> None:
        if isinstance(self.attempt, bool) or not isinstance(self.attempt, int) or self.attempt < 1:
            raise GraphRefused("the publication attempt must be a whole number from 1")


def job_names(lineage: Lineage, attempt: int = 1) -> dict[str, str]:
    """The fixed name of each workflow's job, by document; `attempt` numbers the publication."""
    split12 = lineage.split_id[:12]
    return {
        "ingest": f"fraud-ingest-{lineage.data_sha256[:12]}",
        "split": f"fraud-split-{split12}",
        "training": f"fraud-train-{split12}",
        "evaluation": f"fraud-test-{split12}",
        "publication": f"fraud-publish-{split12}-{attempt}",
    }


def split_paths(split_id: str) -> dict[str, str]:
    """The datastore folder of each part of the split, by role."""
    return {role: f"{STORE}/splits/{split_id}/{role}/" for role in SPLIT_ROLES}


def store_paths(lineage: Lineage, attempt: int = 1) -> dict[str, str]:
    """The other fixed datastore folders; `attempt` numbers the publication's output folder."""
    data, split = lineage.data_sha256, lineage.split_id
    return {
        "ingest_data": f"{STORE}/ingest/{data}/data/",
        "ingest_report": f"{STORE}/ingest/{data}/report/",
        "frozen": f"{STORE}/frozen/{split}/",
        "claims": f"{STORE}/test-claims/{split}/",
        "evaluation": f"{STORE}/evaluation/{split}/",
        "publication": f"{STORE}/publication/{split}/{attempt}/",
    }


def node_name(run_id: str) -> str:
    """A run ID as a node name, for example `search-1-03` as `search_1_03`."""
    return run_id.replace("-", "_")


def _folder(path: str, mode: str) -> dict[str, str]:
    return {"type": "uri_folder", "path": path, "mode": mode}


def _parent(kind: str, name: str) -> str:
    return "${{parent." + kind + "." + name + "}}"


def _node(target: Target, component: str, inputs: dict[str, str]) -> dict[str, Any]:
    node: dict[str, Any] = {
        "type": "command",
        "component": f"file:{target.components}/{COMPONENT_FOLDERS[component]}/component.yml",
        "compute": f"azureml:{target.compute}",
        "resources": {"instance_count": 1},
        "limits": {"timeout": NODE_TIMEOUT_SECONDS},
        "tags": job_tags(target.lineage, component),
        "inputs": inputs,
    }
    if component in ("train", "select", "evaluate", "publish"):
        node["environment_variables"] = dict(JOB_ENVIRONMENT)
    return node


def _pipeline(target: Target, document: str, display_name: str, description: str) -> dict[str, Any]:
    lineage = target.lineage
    return {
        "$schema": PIPELINE_SCHEMA,
        "type": "pipeline",
        "name": job_names(lineage, target.attempt)[document],
        "display_name": display_name,
        "experiment_name": EXPERIMENT,
        "description": description,
        "tags": job_tags(lineage, document),
        "settings": {
            "default_compute": f"azureml:{target.compute}",
            "continue_on_step_failure": False,
            "force_rerun": True,
        },
    }


def _job_inputs(target: Target) -> dict[str, str]:
    lineage = target.lineage
    return {
        "code_commit": lineage.code_commit,
        "environment_sha256": lineage.environment_sha256,
        **{role: _parent("inputs", role) for role in TRAINING_INPUTS},
    }


def ingest_pipeline(target: Target) -> dict[str, Any]:
    """Get creditcard.csv from Kaggle and check it, into fixed folders named by its digest."""
    paths = store_paths(target.lineage)
    document = _pipeline(
        target,
        "ingest",
        "Ingest creditcard.csv",
        "Gets Kaggle mlg-ulb/creditcardfraud version 3 and checks it (#19).",
    )
    document["outputs"] = {
        "data": _folder(paths["ingest_data"], "upload"),
        "report": _folder(paths["ingest_report"], "upload"),
    }
    node = _node(target, "ingest", {"source": "kaggle"})
    node["outputs"] = {name: _parent("outputs", name) for name in ("data", "report")}
    document["jobs"] = {"ingest": node}
    return document


def split_pipeline(target: Target) -> dict[str, Any]:
    """Cut the registered creditcard.csv into the pinned split, at the split's fixed folders."""
    document = _pipeline(
        target,
        "split",
        "Freeze the chronological split",
        "Cuts the registered creditcard.csv by Time into train, validation and test (#20).",
    )
    document["inputs"] = {
        "data": {"type": "uri_file", "path": f"azureml:{ASSET_NAME}:{ASSET_VERSION}"}
    }
    document["outputs"] = {
        role: _folder(path, "upload") for role, path in split_paths(target.lineage.split_id).items()
    }
    node = _node(target, "split", {"data": _parent("inputs", "data")})
    node["outputs"] = {role: _parent("outputs", role) for role in SPLIT_ROLES}
    document["jobs"] = {"split": node}
    return document


def training_pipeline(target: Target) -> dict[str, Any]:
    """The 34 planned runs and the four selection steps; the freeze step's output is the winner.

    Each stage's runs bind the earlier step's output, so, for example, no search trial starts before
    `select_finalists` has chosen the finalists. Every node that may train an encoder classifier
    binds `compare-autoencoder`'s run as its pretrained encoder.
    """
    lineage = target.lineage
    document = _pipeline(
        target,
        "training",
        "Train and choose the fraud model",
        "34 planned runs of at most 60 minutes on one node each, and four selection steps (#25).",
    )
    splits = split_paths(lineage.split_id)
    document["inputs"] = {role: _folder(splits[role], "ro_mount") for role in TRAINING_INPUTS}
    document["outputs"] = {"frozen": _folder(store_paths(lineage)["frozen"], "upload")}
    jobs: dict[str, Any] = {}
    previous = None
    for step in STEPS:
        stage = STEP_STAGE[step]
        runs = stage_runs(stage)
        for run in runs:
            inputs = {"run_id": run.run_id, **_job_inputs(target)}
            if stage in STAGE_NEEDS:
                inputs["selection"] = _parent(
                    "jobs", f"select_{STAGE_NEEDS[stage]}.outputs.selection"
                )
            if run.model == PRETRAINED_MODEL or stage in ("search", "repeat"):
                inputs["pretrained"] = _parent("jobs", f"{node_name(PRETRAINED_RUN)}.outputs.run")
            jobs[node_name(run.run_id)] = _node(target, "train", inputs)
        inputs = {"step": step, **_job_inputs(target)}
        if previous is not None:
            inputs["previous"] = _parent("jobs", f"select_{previous}.outputs.selection")
        for number, run in enumerate(runs, start=1):
            inputs[f"run_{number:02d}"] = _parent("jobs", f"{node_name(run.run_id)}.outputs.run")
        node = _node(target, "select", inputs)
        if step == STEPS[-1]:
            node["outputs"] = {"selection": _parent("outputs", "frozen")}
        jobs[f"select_{step}"] = node
        previous = step
    document["jobs"] = jobs
    return document


def evaluation_pipeline(target: Target) -> dict[str, Any]:
    """The one test of the frozen winner; the only document that binds the test folder."""
    lineage = target.lineage
    paths = store_paths(lineage)
    document = _pipeline(
        target,
        "evaluation",
        "Test the frozen winner once",
        "Scores the held-out test partition once for the frozen winner (#25).",
    )
    splits = split_paths(lineage.split_id)
    document["inputs"] = {
        "frozen": _folder(paths["frozen"], "ro_mount"),
        **{role: _folder(splits[role], "ro_mount") for role in (*TRAINING_INPUTS, "test")},
    }
    document["outputs"] = {
        "claims": _folder(paths["claims"], "rw_mount"),
        "evaluation": _folder(paths["evaluation"], "upload"),
    }
    node = _node(
        target,
        "evaluate",
        {
            **_job_inputs(target),
            "frozen": _parent("inputs", "frozen"),
            "test": _parent("inputs", "test"),
        },
    )
    node["outputs"] = {name: _parent("outputs", name) for name in ("claims", "evaluation")}
    document["jobs"] = {"evaluate": node}
    return document


def publication_pipeline(target: Target) -> dict[str, Any]:
    """Publish the result a failed evaluation job stored, with no test input (#78).

    It mounts the claims folder read-only, as an input, and writes to the folder of its attempt.
    """
    lineage = target.lineage
    paths = store_paths(lineage, target.attempt)
    document = _pipeline(
        target,
        "publication",
        "Publish the stored test result",
        "Publishes the test result a failed evaluation job stored, without reading test (#78).",
    )
    splits = split_paths(lineage.split_id)
    document["inputs"] = {
        "frozen": _folder(paths["frozen"], "ro_mount"),
        **{role: _folder(splits[role], "ro_mount") for role in TRAINING_INPUTS},
        "claims": _folder(paths["claims"], "ro_mount"),
    }
    document["outputs"] = {"evaluation": _folder(paths["publication"], "upload")}
    node = _node(
        target,
        "publish",
        {
            **_job_inputs(target),
            "frozen": _parent("inputs", "frozen"),
            "claims": _parent("inputs", "claims"),
        },
    )
    node["outputs"] = {"evaluation": _parent("outputs", "evaluation")}
    document["jobs"] = {"publish": node}
    return document


BUILDERS = {
    "ingest": ingest_pipeline,
    "split": split_pipeline,
    "training": training_pipeline,
    "evaluation": evaluation_pipeline,
    "publication": publication_pipeline,
}


def _strings(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _strings(key)
            yield from _strings(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _strings(item)


def _allowed_addresses(kind: str, target: Target) -> set[str]:
    lineage = target.lineage
    splits, paths = split_paths(lineage.split_id), store_paths(lineage, target.attempt)
    compute = f"azureml:{target.compute}"
    allowed = {
        "ingest": {paths["ingest_data"], paths["ingest_report"]},
        "split": {f"azureml:{ASSET_NAME}:{ASSET_VERSION}", *splits.values()},
        "training": {*(splits[role] for role in TRAINING_INPUTS), paths["frozen"]},
        "evaluation": {
            *splits.values(),
            paths["frozen"],
            paths["claims"],
            paths["evaluation"],
        },
        "publication": {
            *(splits[role] for role in TRAINING_INPUTS),
            paths["frozen"],
            paths["claims"],
            paths["publication"],
        },
    }
    return {compute, *allowed[kind]}


def check_isolation(kind: str, document: Mapping[str, Any], target: Target) -> None:
    """Refuse a document that binds any storage address its workflow shouldn't.

    It is an allowlist: every `azureml:` string must be one this kind of document may bind. So the
    training and publication documents can't reach the test folder, and training can't reach the
    claim ledger or the raw data asset, by any route. Every binding must name an input, output or
    node of the same document. The test and claims folders may each appear once, at the top, so a
    step reaches them only through `${{parent...}}` and in the mode checked here.
    """
    if kind not in BUILDERS:
        raise GraphRefused(f"the document kind must be one of {', '.join(BUILDERS)}")
    allowed = _allowed_addresses(kind, target)
    problems = []
    for text in _strings(document):
        if text.startswith("azureml:") and text not in allowed:
            problems.append(f"{kind} binds {text}, which it may not")
    protected = {
        "test": split_paths(target.lineage.split_id)["test"],
        "claims": store_paths(target.lineage)["claims"],
    }
    for folder, address in protected.items():
        if sum(text == address for text in _strings(document)) > 1:
            problems.append(f"{kind} binds the {folder} folder more than once")
    declared = {
        "inputs": set(document.get("inputs", {})),
        "outputs": set(document.get("outputs", {})),
        "jobs": set(document.get("jobs", {})),
    }
    for text in _strings(document.get("jobs", {})):
        for where, name in _BINDING.findall(text):
            if name.split(".", 1)[0] not in declared[where]:
                problems.append(f"{kind} binds parent.{where}.{name}, which it doesn't declare")
    if kind == "training" and "test" in declared["inputs"]:
        problems.append("training declares a test input")
    if kind == "evaluation":
        test = document.get("inputs", {}).get("test", {})
        if test.get("mode") != "ro_mount":
            problems.append("evaluation must mount test read-only")
        if document.get("outputs", {}).get("claims", {}).get("mode") != "rw_mount":
            problems.append("evaluation must mount the claims folder read-write")
    if kind == "publication":
        if "test" in declared["inputs"]:
            problems.append("publication declares a test input")
        claims = store_paths(target.lineage)["claims"]
        bound = [
            (where, spec)
            for where in ("inputs", "outputs")
            for spec in document.get(where, {}).values()
            if isinstance(spec, Mapping) and spec.get("path") == claims
        ]
        if bound != [("inputs", _folder(claims, "ro_mount"))]:
            problems.append("publication must mount the claims folder read-only, as an input")
    if problems:
        raise GraphRefused("; ".join(problems))


def documents(target: Target) -> dict[str, dict[str, Any]]:
    """All five documents, each checked by `check_isolation`."""
    built = {}
    for kind, build in BUILDERS.items():
        document = build(target)
        check_isolation(kind, document, target)
        built[kind] = document
    return built


def render(target: Target) -> dict[str, str]:
    """File name to text for the five documents, for `workspace.render.write_specs`."""
    lineage = target.lineage
    header = (
        "# Generated by python -m fraud_detection.pipelines render for commit"
        f" {lineage.code_commit}. Do not edit or commit.\n"
    )
    return {
        f"{kind}.yml": header + json.dumps(document, indent=2) + "\n"
        for kind, document in documents(target).items()
    }


def components_from(folder: Path) -> str:
    """The components folder as seen from folder, for `Target.components`."""
    return Path(os.path.relpath(COMPONENTS, Path(folder).resolve())).as_posix()


assert MAX_STEP_RUNS <= 12, "the select component has inputs run_01 to run_12"
