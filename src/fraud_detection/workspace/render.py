"""Render Azure ML CLI v2 spec files for the chosen region, for #18 to apply after approval.

The files are JSON, which is also valid YAML, so `az ml workspace create --file` and
`az ml compute create --file` read them as they are. They name private resources, so they are
written only to Git-ignored paths and never committed. `render_endpoint` does the same for the
scoring endpoint, its score-only role and the callers' grants, for #28. `render_deployment` writes
the online deployment that serves one registered model version on that endpoint (#81).
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import stat
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from fraud_detection.workspace.config import (
    AUDITED_ACTIONS,
    AUDITED_ASSIGNMENTS,
    ENDPOINT_AUTH_MODE,
    SCORE_ACTION,
    ConfigError,
    PrivateConfig,
    RegionChoice,
    Settings,
    ensure_git_ignored,
    short_hash,
)
from fraud_detection.workspace.costs import plan_lines

WORKSPACE_SCHEMA = "https://azuremlschemas.azureedge.net/latest/workspace.schema.json"
COMPUTE_SCHEMA = "https://azuremlschemas.azureedge.net/latest/amlCompute.schema.json"
ENDPOINT_SCHEMA = "https://azuremlschemas.azureedge.net/latest/managedOnlineEndpoint.schema.json"
DEPLOYMENT_SCHEMA = (
    "https://azuremlschemas.azureedge.net/latest/managedOnlineDeployment.schema.json"
)
DEFAULT_MODEL_PATH = Path(".azureml/model.json")
MAX_MODEL_FILE_BYTES = 65536
# A registered version is a whole number from 1; the deployment is named after it, as fraud-v3.
_VERSION_RE = re.compile(r"[1-9][0-9]{0,9}")
_COMMIT_RE = re.compile(r"[0-9a-f]{40}")


@dataclass(frozen=True)
class RegisteredModel:
    """One registered version of the model, as `az ml model show` reports it (see `read_model`).

    `resource_id` is its Azure resource ID, for example `/subscriptions/<id>/resourceGroups/<rg>/
    providers/Microsoft.MachineLearningServices/workspaces/<ws>/models/fraud-detection/versions/3`.
    """

    resource_id: str
    name: str
    version: str
    tags: dict[str, str]


def _names(keys: list[str]) -> str:
    """Keys for a message, escaped and cut short, so an odd key can't break or flood the output."""
    shown = [ascii(key)[:40] for key in keys[:5]]
    return ", ".join(shown) + (f" and {len(keys) - 5} more" if len(keys) > 5 else "")


def _checked_tags(tags: Mapping[Any, object]) -> tuple[dict[str, str], list[str]]:
    """The 12 served tags, and the problems `init()` would refuse them for, naming keys only.

    For example, an extra tag `x` gives `model file: tags other than the 12 served ones: 'x'`.
    """
    from fraud_detection.serving import SERVED_TAGS, ServingRefused, served_tags

    extra = sorted((key for key in tags if key not in SERVED_TAGS), key=str)
    problems = []
    if extra:
        problems.append(
            f"model file: tags other than the {len(SERVED_TAGS)} served ones: {_names(extra)}"
        )
    try:
        checked = served_tags({key: value for key, value in tags.items() if key in SERVED_TAGS})
    except ServingRefused as error:
        return {}, [*problems, f"model file: {error}"]
    return checked, problems


def _spec_bodies(
    settings: Settings, private: PrivateConfig, region: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    workspace = settings.workspace
    compute = settings.compute
    workspace_spec = {
        "$schema": WORKSPACE_SCHEMA,
        "name": private.workspace_name,
        "resource_group": private.resource_group,
        "location": region,
        "display_name": workspace.display_name,
        "description": workspace.description,
        "hbi_workspace": workspace.hbi_workspace,
        # Azure ML's default, written out so it is approved knowingly (D-17): the workspace
        # identity gets the Azure AI Administrator role on its dedicated resource group.
        "allow_roleassignment_on_rg": True,
        "tags": dict(sorted(workspace.tags.items())),
    }
    compute_spec = {
        "$schema": COMPUTE_SCHEMA,
        "name": compute.name,
        "type": "amlcompute",
        "size": compute.size,
        "tier": compute.tier,
        "min_instances": compute.min_instances,
        "max_instances": compute.max_instances,
        "idle_time_before_scale_down": compute.idle_time_before_scale_down,
        "ssh_public_access_enabled": compute.ssh_public_access_enabled,
        "identity": {"type": compute.identity},
    }
    return workspace_spec, compute_spec


def fingerprint(settings: Settings, private: PrivateConfig, region: str) -> str:
    """A short hash of the plan, to match rendered files to the estimate that was approved.

    It covers the inputs and what the code makes of them: the spec files `render` writes and the
    meters `estimate` prices. So a code change to either changes the fingerprint too. The endpoint
    name and callers are left out: they don't change the workspace, and #28 sets them later.
    """
    workspace_private = asdict(private)
    del workspace_private["endpoint_name"], workspace_private["approved_callers"]
    return short_hash(
        {
            "settings": asdict(settings),
            "private": workspace_private,
            "region": region,
            "specs": _spec_bodies(settings, private, region),
            "meters": [asdict(line) for line in plan_lines(settings, region)],
        }
    )


def render_specs(
    settings: Settings, private: PrivateConfig, choice: RegionChoice
) -> dict[str, str]:
    """Return file name to text for workspace.yml, compute.yml and target.json."""
    if choice.status != "chosen" or choice.region is None:
        raise ConfigError(
            ["render needs a chosen region; run validate and finish the checks first"]
        )
    region = choice.region
    stamp = fingerprint(settings, private, region)
    header = (
        f"# Generated by python -m fraud_detection.workspace render for {region}"
        f" (fingerprint {stamp}). Do not commit.\n"
    )
    workspace_spec, compute_spec = _spec_bodies(settings, private, region)
    target = {
        "subscription_id": private.subscription_id,
        "resource_group": private.resource_group,
        "workspace_name": private.workspace_name,
        "location": region,
        "compute_name": settings.compute.name,
        "fingerprint": stamp,
    }
    return {
        "workspace.yml": header + json.dumps(workspace_spec, indent=2) + "\n",
        "compute.yml": header + json.dumps(compute_spec, indent=2) + "\n",
        "target.json": json.dumps(target, indent=2) + "\n",
    }


def _resource_group_scope(private: PrivateConfig) -> str:
    subscription = private.subscription_id.lower()
    return f"/subscriptions/{subscription}/resourceGroups/{private.resource_group}"


def endpoint_scope(private: PrivateConfig) -> str:
    """The Azure resource ID of the scoring endpoint, where the callers' grants go."""
    if private.endpoint_name is None:
        raise ConfigError(["the private file sets no endpoint_name"])
    return (
        f"{_resource_group_scope(private)}/providers/Microsoft.MachineLearningServices"
        f"/workspaces/{private.workspace_name}/onlineEndpoints/{private.endpoint_name}"
    )


def render_endpoint(settings: Settings, private: PrivateConfig) -> dict[str, str]:
    """Return file name to text for endpoint.yml, scorer_role.json and caller_grants.json.

    `endpoint.yml` is the `az ml online-endpoint create --file` spec, with Entra tokens only.
    `scorer_role.json` is a custom role that can only call the endpoint, in the shape `az role
    definition create --role-definition` reads. `caller_grants.json` lists one grant of that role
    per approved caller at the endpoint, and the `access_check` #28 must pass first: no one but the
    approved callers may hold any of its actions there, through any of its assignment kinds.
    """
    problems = []
    if settings.hosting.auth_mode != ENDPOINT_AUTH_MODE:
        problems.append(f"endpoint needs auth_mode {ENDPOINT_AUTH_MODE} in [hosting]")
    if private.endpoint_name is None:
        problems.append("endpoint needs endpoint_name in the private file")
    if not private.approved_callers:
        problems.append(
            "endpoint needs at least one [[approved_callers]] table in the private file"
        )
    if problems:
        raise ConfigError(problems)
    role_name = f"Fraud scoring caller ({private.resource_group})"
    endpoint = {
        "$schema": ENDPOINT_SCHEMA,
        "name": private.endpoint_name,
        "auth_mode": settings.hosting.auth_mode,
        "description": "Scores one payment for the fraud detection demo (#27);"
        " #28 deletes it within two hours.",
        "tags": dict(sorted(settings.workspace.tags.items())),
    }
    role = {
        "Name": role_name,
        "IsCustom": True,
        "Description": "Call the fraud scoring endpoint, and nothing else (#27).",
        "Actions": [SCORE_ACTION],
        "NotActions": [],
        "DataActions": [],
        "NotDataActions": [],
        "AssignableScopes": [_resource_group_scope(private)],
    }
    callers = private.approved_callers
    grants = {
        "role": role_name,
        "scope": endpoint_scope(private),
        "grants": [
            {"object_id": caller.object_id, "principal_type": caller.principal_type}
            for caller in callers
        ],
        "access_check": {
            "auth_mode": settings.hosting.auth_mode,
            "approved_object_ids": [caller.object_id for caller in callers],
            "actions": list(AUDITED_ACTIONS),
            "match": "fraud_detection.workspace.config.role_allows",
            "assignments": list(AUDITED_ASSIGNMENTS),
        },
    }
    stamp = short_hash(
        {
            "settings": asdict(settings),
            "private": asdict(private),
            "files": [endpoint, role, grants],
        }
    )
    grants["fingerprint"] = stamp
    header = (
        "# Generated by python -m fraud_detection.workspace endpoint"
        f" (fingerprint {stamp}). Do not commit.\n"
    )
    return {
        "endpoint.yml": header + json.dumps(endpoint, indent=2) + "\n",
        "scorer_role.json": json.dumps(role, indent=2) + "\n",
        "caller_grants.json": json.dumps(grants, indent=2) + "\n",
    }


def read_model(path: Path = DEFAULT_MODEL_PATH) -> RegisteredModel:
    """The registered version that #28 saved with `az ml model show` (see the README).

    The file is one JSON object with the version's `id`, `name`, `version` and `tags`, for example
    `{"id": "azureml:/subscriptions/…/models/fraud-detection/versions/3", "name": "fraud-detection",
    "version": "3", "tags": {"threshold": "-0.05", …}}`. The `azureml:` that `az ml` puts before the
    ID is dropped. Other keys are ignored. It must be Git-ignored, because the ID names the
    subscription. The tags must pass the same check the endpoint's `init()` runs. A refusal names a
    key, never a value.
    """
    # Imported here: serving loads PyTorch, and the driver imports this module.
    from fraud_detection.pipelines.driver import MODEL_NAME
    from fraud_detection.scoring import _loads, _Unreadable

    ensure_git_ignored(path, "model file")
    try:
        # Non-blocking, so a FIFO at the path is refused below instead of waiting for a writer.
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(descriptor, "rb") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise ConfigError([f"model file: {path} is not a regular file"])
            raw = handle.read(MAX_MODEL_FILE_BYTES + 1)
    except FileNotFoundError:
        raise ConfigError(
            [f"model file: {path} does not exist; save it with az ml model show (see the README)"]
        ) from None
    except OSError as error:
        raise ConfigError([f"model file: {path} could not be read ({error.strerror})"]) from None
    try:
        data = _loads(raw, MAX_MODEL_FILE_BYTES, "model file", parse_float=float, parse_int=int)
    except _Unreadable as error:
        raise ConfigError([str(error)]) from None
    if not isinstance(data, dict):
        raise ConfigError(["model file: must be a JSON object with id, name, version and tags"])
    problems = []
    resource_id, name, version, tags = (data.get(key) for key in ("id", "name", "version", "tags"))
    if isinstance(resource_id, str):
        resource_id = resource_id.removeprefix("azureml:")
    if not isinstance(resource_id, str) or not resource_id:
        problems.append("model file: id must be the version's Azure resource ID")
    if name != MODEL_NAME:
        problems.append(f"model file: name must be {MODEL_NAME}")
    if isinstance(version, int) and not isinstance(version, bool):
        version = str(version)
    if not isinstance(version, str) or not _VERSION_RE.fullmatch(version):
        problems.append('model file: version must be a whole number from 1, such as "3"')
    if not isinstance(tags, Mapping):
        problems.append("model file: tags must be an object of the 12 served tags")
    else:
        tags, tag_problems = _checked_tags(tags)
        problems += tag_problems
    if problems:
        raise ConfigError(problems)
    return RegisteredModel(resource_id=resource_id, name=name, version=version, tags=tags)


def model_version_id(private: PrivateConfig, version: str) -> str:
    """The Azure resource ID that version of the model has in the private file's workspace."""
    from fraud_detection.pipelines.driver import MODEL_NAME

    return (
        f"{_resource_group_scope(private)}/providers/Microsoft.MachineLearningServices"
        f"/workspaces/{private.workspace_name}/models/{MODEL_NAME}/versions/{version}"
    )


def render_deployment(
    settings: Settings,
    private: PrivateConfig,
    model: RegisteredModel,
    out_dir: Path,
    commit: str,
) -> dict[str, str]:
    """Return file name to text for deployment.yml, the `az ml online-deployment create` spec.

    The deployment, `fraud-v<version>` on the private file's endpoint, runs `src/score.py` with the
    approved hosting, in the jobs' pinned image with `components/serve/environment.yml`. It sets
    `FRAUD_MODEL_TAGS` to the version's 12 tags as one JSON object, and the text is checked with the
    same `served_tags` call `init()` makes, so a spec that renders is one the endpoint can start
    with. `code` and `conda_file` are relative to out_dir, which must be inside this checkout and
    not in a Git repository nested in it: Azure ML reads local paths only in the spec's own Git
    repository. commit is the reviewed commit of `src/` (`driver.clean_commit`); it goes in the
    deployment's `code_commit` tag.
    """
    from fraud_detection.pipelines.driver import MODEL_NAME
    from fraud_detection.pipelines.graph import (
        JOB_IMAGE,
        ROOT,
        SERVE_ENVIRONMENT_FILE,
        environment_sha256,
    )
    from fraud_detection.serving import SERVED_TAGS, TAGS_VARIABLE, ServingRefused, served_tags

    problems = []
    if private.endpoint_name is None:
        problems.append("deployment needs endpoint_name in the private file")
    if model.name != MODEL_NAME or not _VERSION_RE.fullmatch(model.version):
        problems.append(f"model file: must name a version of {MODEL_NAME}")
    elif model.resource_id.lower() != model_version_id(private, model.version).lower():
        problems.append(
            f"model file: id is not version {model.version} of {MODEL_NAME} in this workspace"
        )
    if not _COMMIT_RE.fullmatch(commit):
        problems.append("deployment needs the 40-character commit of src/")
    out = Path(out_dir).resolve()
    if not out.is_relative_to(ROOT):
        problems.append(
            "--out must be a folder inside this checkout; Azure ML reads src/ and the conda file"
            " only from the spec's own Git repository"
        )
    elif any(
        os.path.lexists(folder / ".git")
        for folder in [out, *out.parents]
        if folder != ROOT and folder.is_relative_to(ROOT)
    ):
        problems.append(
            "--out must not be inside a Git repository nested in this checkout; Azure ML would"
            " look for src/ and the conda file in that repository"
        )
    checked, tag_problems = _checked_tags(model.tags)
    problems += tag_problems
    tags_text = ""
    if not tag_problems:
        tags_text = json.dumps({key: checked[key] for key in SERVED_TAGS}, separators=(",", ":"))
        try:
            served_tags(tags_text)
        except ServingRefused as error:
            problems.append(f"model file: {error}")
    if problems:
        raise ConfigError(problems)
    name = f"fraud-v{model.version}"
    deployment = {
        "$schema": DEPLOYMENT_SCHEMA,
        "name": name,
        "endpoint_name": private.endpoint_name,
        "description": f"Serves {MODEL_NAME} version {model.version} with src/score.py (#81);"
        " #28 deletes it with the endpoint.",
        "model": f"azureml:{MODEL_NAME}:{model.version}",
        "code_configuration": {
            "code": Path(os.path.relpath(ROOT / "src", out)).as_posix(),
            "scoring_script": "score.py",
        },
        "environment": {
            "image": JOB_IMAGE,
            "conda_file": Path(os.path.relpath(SERVE_ENVIRONMENT_FILE, out)).as_posix(),
        },
        "environment_variables": {TAGS_VARIABLE: tags_text},
        "instance_type": settings.hosting.instance_type,
        "instance_count": settings.hosting.instance_count,
        "tags": dict(sorted({**settings.workspace.tags, "code_commit": commit}.items())),
    }
    stamp = short_hash(
        {
            "settings": asdict(settings),
            "private": asdict(private),
            "model": asdict(model),
            "commit": commit,
            "files": [deployment],
            "environment_sha256": environment_sha256(SERVE_ENVIRONMENT_FILE, JOB_IMAGE),
        }
    )
    header = (
        "# Generated by python -m fraud_detection.workspace deployment"
        f" (fingerprint {stamp}). Do not commit.\n"
    )
    return {"deployment.yml": header + json.dumps(deployment, indent=2) + "\n"}


def write_specs(specs: dict[str, str], out_dir: Path) -> list[Path]:
    """Write the files, readable only by their owner, after checking that Git ignores each one.

    Every file is staged first and only then moved into place. A failed write leaves the previous
    files as they were; a failed move removes the whole set and re-raises the move's error. Each
    file also carries the plan's fingerprint, so a set left mixed by a failed clean-up still shows.
    A path that is a link or anything but a regular file is refused, because the move would replace
    the link itself, which the Git check didn't look at. A leftover staged file is removed and
    created again, so a hard link there can't carry the text into another file.
    """
    paths = [out_dir / name for name in sorted(specs)]
    staged = {path: path.with_name(f".{path.name}.partial") for path in paths}
    for path in [*paths, *staged.values()]:
        try:
            mode = os.lstat(path).st_mode
        except FileNotFoundError:
            mode = None
        if mode is not None and not stat.S_ISREG(mode):
            raise ConfigError([f"rendered file: {path} is not a regular file; remove it first"])
        ensure_git_ignored(path, "rendered file")
    out_dir.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        for path, partial in staged.items():
            partial.unlink(missing_ok=True)
            descriptor = os.open(partial, flags, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(specs[path.name])
            partial.chmod(0o600)
    except BaseException:
        _remove_quietly(staged.values())
        raise
    try:
        for path, partial in staged.items():
            os.replace(partial, path)
    except BaseException:
        _remove_quietly([*staged.values(), *paths])
        raise
    return paths


def _remove_quietly(paths: Iterable[Path]) -> None:
    for path in paths:
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)
