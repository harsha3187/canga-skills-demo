"""Submit the four workflows and register what they make, for the owner (#25).

`python -m fraud_detection.pipelines run prepare | train | evaluate | publish` renders the five
documents again, then:

- `prepare` runs the ingest job, registers its checked CSV as `creditcardfraud` version 1, and runs
  the split job.
- `train` checks the settings and the live cluster against the plan, runs the training job, and
  then evaluates, as below. It never submits a second training job: a job that failed or was
  cancelled is refused, because the 34 runs are all decision #9 allows. Ask the owner.
- `evaluate` runs the one test of the frozen winner, then registers it as model `fraud-detection`.
- `publish [--attempt N]` is only for an evaluation job that ended Failed or Canceled after it
  stored its result, for example when MLflow failed after the test (#78). It runs a publication
  job that has no test input, so it can't read test, then registers its output as `evaluate`
  would. Attempt 1 is the default; attempt N+1 runs only after attempt N also ended Failed or
  Canceled, and each attempt has its own job name and output folder.

Each job has a fixed name, so running a command again resumes instead of repeating. For example,
if the laptop sleeps while `fraud-train-3f2a…` runs, `run train` finds that job, waits for it, and
goes on to the test.

The driver polls each job's status and prints only job names, node names and statuses. It never
streams logs, and never prints a URL, a resource ID or an exception's text. The Azure ML SDK
(`azure-ai-ml`, `azure-identity`) is imported only inside `AzureMLJobs`, so nothing else needs it.
"""

import contextlib
import io
import itertools
import logging
import math
import os
import re
import stat
import subprocess
import tempfile
import time
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from fraud_detection.ingestion.ingest import REPORT_NAME
from fraud_detection.ingestion.registration import (
    AzureCallFailed,
    AzureMLDataAssets,
    register_validated_csv,
)
from fraud_detection.ingestion.source import ASSET_NAME, ASSET_VERSION, FILE_NAME
from fraud_detection.pipelines.evaluate import (
    BUNDLE_FILES,
    BUNDLE_FOLDER,
    EVALUATION_FORMAT,
    EVALUATION_NAME,
    load_scoring_model,
    scoring_tags,
)
from fraud_detection.pipelines.graph import (
    ROOT,
    Target,
    components_from,
    environment_sha256,
    job_names,
    node_name,
    render,
    store_paths,
)
from fraud_detection.pipelines.plan import CLUSTER_SIZE, RUN_IDS, check_limits, planned
from fraud_detection.pipelines.runs import (
    Lineage,
    RunRefused,
    copy_files,
    job_lineage,
    read_json,
)
from fraud_detection.pipelines.select import STEPS
from fraud_detection.workspace.config import (
    RENDER_DIR,
    PrivateConfig,
    Settings,
    _git,
    load_private,
    load_settings,
)
from fraud_detection.workspace.render import write_specs

RENDERED = RENDER_DIR / "pipelines"
POLL_SECONDS = 60
COMPLETED = "Completed"
# Statuses of a job that may still complete; any other status ends the wait.
ACTIVE = frozenset(
    {
        "NotStarted",
        "Starting",
        "Provisioning",
        "Preparing",
        "Queued",
        "Running",
        "Finalizing",
        "CancelRequested",
    }
)
# The only statuses after which a stored test result may be published (#78). An unknown status
# is refused, so a job that may still write its own output never races a publication.
ENDED_UNFINISHED = frozenset({"Failed", "Canceled"})
MODEL_NAME = "fraud-detection"
LINEAGE_TAGS = ("code_commit", "environment_sha256", "data_sha256", "split_id")
PREPARATION_TAGS = ("data_sha256", "split_id")
NODE_NAMES = frozenset(
    {*(node_name(run_id) for run_id in RUN_IDS), *(f"select_{s}" for s in STEPS)}
)
_HEX12 = re.compile(r"[0-9a-f]{12}")
_HEX40 = re.compile(r"[0-9a-f]{40}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
# The form of MLflow run ID that `tracking.payload_run` accepts.
_MLFLOW_RUN_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
_STATUS = re.compile(r"[A-Za-z]{1,40}")
# One escape in a path Git quotes: a backslash and a letter or symbol, or three octal digits.
_GIT_ESCAPE = re.compile(r"\\(?:[0-7]{3}|.)")
# What each escape of a letter or symbol stands for.
_GIT_ESCAPED = dict(zip('abtnvfr"\\', '\a\b\t\n\v\f\r"\\', strict=True))
_GIT_TIMEOUT_SECONDS = 30


class DriverRefused(Exception):
    """The driver stopped before submitting or registering anything more. Safe to show."""


class IgnoredFilesInSrc(DriverRefused):
    """`src/` holds files that Git ignores, which a job's upload could take."""

    def __init__(self) -> None:
        super().__init__(
            "src/ holds files that Git ignores, which a job could upload; list them with"
            " `git status --ignored src`, move them out of src/, then run again"
        )


@dataclass(frozen=True)
class JobInfo:
    status: str
    tags: dict[str, str]


@dataclass(frozen=True)
class Cluster:
    size: str
    min_instances: int
    max_instances: int
    idle_time_before_scale_down: int


ModelView = Literal["active", "all", "archived"]


class Jobs(Protocol):
    """What the driver needs from the workspace. `AzureMLJobs` is the real one."""

    def get(self, name: str) -> JobInfo | None: ...

    def submit(self, document: Path, name: str) -> None: ...

    def nodes(self, name: str) -> list[tuple[str, str]]: ...

    def download(self, name: str, output: str, destination: Path) -> Path: ...

    def cluster(self, name: str) -> Cluster: ...

    def models(self, name: str, view: ModelView = "active") -> list[tuple[str, dict[str, str]]]:
        """The model's active, archived or all versions, each with its tags."""
        ...

    def register_model(
        self, name: str, path: Path, tags: dict[str, str], description: str
    ) -> str: ...

    def data_assets(self) -> Any: ...


class AzureMLJobs:
    """`Jobs` over an azure.ai.ml MLClient. Only `ResourceNotFoundError` means "absent"."""

    def __init__(self, client: Any, credential: Any) -> None:
        self._client = client
        self._credential = credential

    @classmethod
    def connect(cls, private: PrivateConfig) -> "AzureMLJobs":
        from azure.ai.ml import MLClient
        from azure.identity import DefaultAzureCredential

        credential = DefaultAzureCredential()
        client = MLClient(
            credential,
            subscription_id=private.subscription_id,
            resource_group_name=private.resource_group,
            workspace_name=private.workspace_name,
            show_progress=False,
        )
        return cls(client, credential)

    def get(self, name: str) -> JobInfo | None:
        from azure.core.exceptions import ResourceNotFoundError

        try:
            job = self._client.jobs.get(name)
        except ResourceNotFoundError:
            return None
        return JobInfo(status=str(job.status), tags={**(job.tags or {})})

    def submit(self, document: Path, name: str) -> None:
        from azure.ai.ml import load_job

        job = load_job(source=document)
        if job.name != name:
            raise DriverRefused(f"the rendered document is not job {name}")
        with _no_direct_output():
            created = self._client.jobs.create_or_update(job)
        if created.name != name:
            raise DriverRefused(f"Azure ML named the job differently from {name}")

    def nodes(self, name: str) -> list[tuple[str, str]]:
        return [
            (str(child.display_name), str(child.status))
            for child in self._client.jobs.list(parent_job_name=name)
        ]

    def download(self, name: str, output: str, destination: Path) -> Path:
        with _no_direct_output():
            self._client.jobs.download(
                name=name, output_name=output, download_path=str(destination)
            )
        return destination / "named-outputs" / output

    def cluster(self, name: str) -> Cluster:
        compute = self._client.compute.get(name)
        return Cluster(
            size=str(compute.size),
            min_instances=int(compute.min_instances),
            max_instances=int(compute.max_instances),
            idle_time_before_scale_down=int(compute.idle_time_before_scale_down),
        )

    def models(self, name: str, view: ModelView = "active") -> list[tuple[str, dict[str, str]]]:
        from azure.ai.ml.constants import ListViewType
        from azure.core.exceptions import ResourceNotFoundError

        list_view_type = {
            "active": ListViewType.ACTIVE_ONLY,
            "all": ListViewType.ALL,
            "archived": ListViewType.ARCHIVED_ONLY,
        }[view]
        try:
            return [
                (str(model.version), {**(model.tags or {})})
                for model in self._client.models.list(name=name, list_view_type=list_view_type)
            ]
        except ResourceNotFoundError:
            return []

    def register_model(self, name: str, path: Path, tags: dict[str, str], description: str) -> str:
        from azure.ai.ml.constants import AssetTypes
        from azure.ai.ml.entities import Model

        # A local folder is uploaded as a new copy; a datastore path would stay writable.
        model = Model(
            name=name,
            path=str(path),
            type=AssetTypes.CUSTOM_MODEL,
            tags=tags,
            description=description,
        )
        with _no_direct_output():
            return str(self._client.models.create_or_update(model).version)

    def data_assets(self) -> AzureMLDataAssets:
        return AzureMLDataAssets(self._client, self._credential)


@contextlib.contextmanager
def _no_direct_output() -> Iterator[None]:
    """Drop what the SDK prints itself, such as the colour reset its uploader prints to stderr."""
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        yield


@contextlib.contextmanager
def quiet_sdk() -> Iterator[None]:
    """Keep the Azure SDK's own log lines and warnings off the screen while the driver runs.

    The SDK logs to stderr, for example "Downloading artifact <URL> to <folder>" or notices with
    links. The driver's own `print` lines still show, and errors still raise.
    """
    previous = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield
    finally:
        logging.disable(previous)


def _unescape(escape: re.Match[str]) -> str:
    code = escape[0][1:]
    return chr(int(code, 8)) if len(code) == 3 else _GIT_ESCAPED[code]


def _unquote(path: str) -> bytes | None:
    """The bytes of a path Git printed with core.quotePath=true, or None if it can't be read."""
    if not path.isascii():
        return None
    if not path.startswith('"'):
        return path.encode("ascii")
    inner = path[1:-1]
    if len(path) < 2 or not path.endswith('"'):
        return None
    if any(len(code) == 2 and code[1] not in _GIT_ESCAPED for code in _GIT_ESCAPE.findall(inner)):
        return None
    return _GIT_ESCAPE.sub(_unescape, inner).encode("latin-1")


def _upload_leaves_out(root: Path, path: str) -> bool:
    """Whether every upload of `src/` leaves out this Git-ignored path, written as Git quotes it.

    Only a plain file in a `__pycache__` folder is: a component's upload always adds that rule,
    and `src/.amlignore` holds it for the deployment's. But the SDK's rules don't match across a
    line break, so `src/odd<line break>dir/__pycache__/kaggle.json` goes up (#85). So can
    `src/__pycache__/odd<line break>dir/x.csv`, with an SDK that checks each file rather than
    skipping a left-out folder, such as the 1.35.2 an `az ml` extension may hold. That SDK also
    follows a link and checks only the path it leads to, so a link `src/__pycache__/k` to
    `~/.ssh` would upload the keys. Git lists that link as one ignored file. So a path with a line
    break anywhere, or one that isn't a plain file, is refused.
    """
    name = _unquote(path)
    if name is None or b"\n" in name or b"__pycache__" not in name.split(b"/")[:-1]:
        return False
    try:
        return stat.S_ISREG(os.lstat(root / os.fsdecode(name)).st_mode)
    except OSError:
        return False


def clean_commit(root: Path = ROOT) -> str:
    """The commit at HEAD, refused while `src/` or `components/` differ from it.

    Jobs upload those folders from the working tree, so a job's `code_commit` is true only when
    they match the commit. A file that Git ignores isn't a change, but a job could still upload
    it, so one in `src/` is refused too. For example, `src/out/creditcard.csv` or a Vim swap file
    of `src/kaggle.json`. Only plain files in `__pycache__` folders are allowed, because the upload
    leaves them out, unless the path has a line break in it (`_upload_leaves_out`). Git quotes
    paths it can't print as plain ASCII, so any file name can be checked.

    This is the only check that sees every file the upload could take. `src/.amlignore` misses
    `src/KAGGLE.JSON` (#82) and files below a folder whose name holds a line break (#85), so
    `src/` is uploaded only through the driver and `workspace deployment`, which call this.
    """
    try:
        changed = _git(
            ["status", "--porcelain", "--untracked-files=all", "--", "src", "components"], root
        )
        ignored = _git(
            [
                *("-c", "core.quotePath=true", "ls-files", "--others", "--ignored"),
                *("--exclude-standard", "--", "src"),
            ],
            root,
        )
        head = _git(["rev-parse", "--verify", "HEAD^{commit}"], root)
    except (OSError, subprocess.TimeoutExpired):
        raise DriverRefused("Git could not report the commit") from None
    if changed.returncode != 0 or ignored.returncode != 0 or head.returncode != 0:
        raise DriverRefused("Git could not report the commit")
    if changed.stdout.strip():
        raise DriverRefused("src/ or components/ has changes; commit them, then run again")
    if any(path and not _upload_leaves_out(root, path) for path in ignored.stdout.split("\n")):
        raise IgnoredFilesInSrc
    commit = head.stdout.strip()
    if not _HEX40.fullmatch(commit):
        raise DriverRefused("HEAD is not a SHA-1 commit")
    return commit


@dataclass(frozen=True)
class Owner:
    """How the commands reach Git, Azure ML and the clock. Tests pass fakes."""

    connect: Callable[[PrivateConfig], Jobs] = AzureMLJobs.connect
    commit: Callable[[], str] = clean_commit
    sleep: Callable[[float], None] = time.sleep
    out: Path = field(default=RENDERED)


def _target(settings: Settings, owner: Owner, attempt: int = 1) -> Target:
    check_limits(settings)
    lineage = job_lineage(owner.commit(), environment_sha256())
    return Target(lineage, settings.compute.name, components_from(owner.out), attempt)


def render_command(settings_path: Path, owner: Owner) -> int:
    target = _target(load_settings(settings_path), owner)
    paths = write_specs(render(target), owner.out)
    names = ", ".join(path.name for path in paths)
    print(f"rendered {names} for commit {target.lineage.code_commit} in {owner.out}")
    for kind, name in job_names(target.lineage).items():
        print(f"{kind}: job {name}")
    return 0


def run_command(
    workflow: str,
    settings_path: Path,
    private_path: Path,
    owner: Owner,
    attempt: int | None = None,
) -> int:
    if attempt is not None and workflow != "publish":
        raise DriverRefused("--attempt numbers a publication; use it only with run publish")
    settings = load_settings(settings_path)
    target = _target(settings, owner, 1 if attempt is None else attempt)
    private = load_private(private_path, settings)
    write_specs(render(target), owner.out)
    with quiet_sdk():
        jobs = owner.connect(private)
        if workflow == "prepare":
            prepare(jobs, target, owner)
        elif workflow == "train":
            check_cluster(jobs.cluster(settings.compute.name), settings)
            train(jobs, target, owner)
            evaluate(jobs, target, owner)
        elif workflow == "publish":
            publish(jobs, target, owner)
        else:
            evaluate(jobs, target, owner)
    return 0


def _status(job: JobInfo) -> str:
    return job.status if _STATUS.fullmatch(job.status) else "an unknown status"


def _check_tags(name: str, job: JobInfo, lineage: Lineage, keys: Iterable[str]) -> None:
    expected = lineage.to_json()
    for key in keys:
        if job.tags.get(key) != expected[key]:
            if key == "code_commit" and _HEX40.fullmatch(str(job.tags.get(key))):
                raise DriverRefused(
                    f"{name} was submitted from commit {job.tags[key]}; check it out to go on"
                )
            raise DriverRefused(f"{name} has another {key} than this checkout; ask the owner")


def _wait(jobs: Jobs, name: str, owner: Owner) -> str:
    last = None
    while True:
        job = jobs.get(name)
        if job is None:
            raise DriverRefused(f"{name} is no longer in the workspace; ask the owner")
        status = _status(job)
        if status != last:
            print(f"{name}: {status}")
            last = status
        if job.status not in ACTIVE:
            return job.status
        owner.sleep(POLL_SECONDS)


def _check_checkout(name: str, target: Target, owner: Owner) -> None:
    """Refuse to submit job name unless the checkout is still the clean commit in its tags.

    The SDK uploads `src/` and reads `components/` from the checkout when a job is submitted, which
    can be hours after the command checked them, for example the test after training. If another
    branch were checked out by then, the job would run that branch's code under this commit's tags.
    """
    expected = target.lineage.code_commit
    try:
        unchanged = owner.commit() == expected
    except IgnoredFilesInSrc as error:
        raise DriverRefused(f"{name} was not submitted: {error}") from None
    except DriverRefused:
        unchanged = False
    if not unchanged:
        raise DriverRefused(
            f"{name} was not submitted: src/ and components/ are no longer commit {expected};"
            " check it out with no changes, then run again"
        )


def _complete(
    jobs: Jobs,
    kind: str,
    target: Target,
    owner: Owner,
    keys: Iterable[str],
    failed: str,
    unfinished: str | None = None,
) -> str:
    """Submit the job of kind unless it exists, wait for it, and refuse unless it completed.

    The refusal says `unfinished`, if given, after the job ended Failed or Canceled, and `failed`
    after any other ending, for example NotResponding, which only the owner can judge.
    """
    name = job_names(target.lineage, target.attempt)[kind]
    job = jobs.get(name)
    if job is None:
        _check_checkout(name, target, owner)
        jobs.submit(owner.out / f"{kind}.yml", name)
        print(f"{name}: submitted")
    else:
        _check_tags(name, job, target.lineage, keys)
        print(f"{name}: already submitted, so it is not submitted again")
    status = _wait(jobs, name, owner)
    if status != COMPLETED:
        for node, node_status in jobs.nodes(name):
            if node in NODE_NAMES and node_status != COMPLETED:
                print(f"  {node}: {node_status if _STATUS.fullmatch(node_status) else 'unknown'}")
        why = unfinished if unfinished and status in ENDED_UNFINISHED else failed
        raise DriverRefused(f"{name} ended {_status(JobInfo(status, {}))}: {why}")
    return name


def _require_completed(
    jobs: Jobs, kind: str, target: Target, keys: Iterable[str], hint: str
) -> None:
    name = job_names(target.lineage, target.attempt)[kind]
    job = jobs.get(name)
    if job is None or job.status != COMPLETED:
        raise DriverRefused(f"{name} has not completed; {hint}")
    _check_tags(name, job, target.lineage, keys)


def prepare(jobs: Jobs, target: Target, owner: Owner) -> None:
    """Ingest, register `creditcardfraud` version 1, then split into the pinned split's folders."""
    lineage = target.lineage
    ingest = _complete(
        jobs,
        "ingest",
        target,
        owner,
        PREPARATION_TAGS,
        "its report says why; a job name is used once, so ask the owner",
    )
    with tempfile.TemporaryDirectory() as scratch:
        report = read_json(jobs.download(ingest, "report", Path(scratch)) / REPORT_NAME)
    csv_uri = store_paths(lineage)["ingest_data"] + FILE_NAME
    registration = register_validated_csv(jobs.data_assets(), report, csv_uri)
    print(f"{ASSET_NAME} version {ASSET_VERSION}: {registration.action}")
    _complete(
        jobs,
        "split",
        target,
        owner,
        PREPARATION_TAGS,
        "its manifest says why; a job name is used once, so ask the owner",
    )


def check_cluster(cluster: Cluster, settings: Settings) -> None:
    """Refuse a live cluster that differs from the approved settings."""
    compute = settings.compute
    problems = []
    if cluster.size.lower() != CLUSTER_SIZE.lower():
        problems.append(f"its size is not {CLUSTER_SIZE}")
    for key in ("min_instances", "max_instances", "idle_time_before_scale_down"):
        if getattr(cluster, key) != getattr(compute, key):
            problems.append(f"its {key} is not {getattr(compute, key)}")
    if problems:
        raise DriverRefused(
            f"cluster {compute.name} differs from the settings: {'; '.join(problems)}"
        )


def train(jobs: Jobs, target: Target, owner: Owner) -> None:
    """Run the one training job of the pinned split, or wait for the one already submitted."""
    _require_completed(jobs, "split", target, PREPARATION_TAGS, "run prepare first")
    _complete(
        jobs,
        "training",
        target,
        owner,
        LINEAGE_TAGS,
        "the planned runs are used, so limits are exhausted; ask the owner (decision #9)",
    )


def evaluate(jobs: Jobs, target: Target, owner: Owner) -> None:
    """Run the one test of the frozen winner, then register it as model `fraud-detection`."""
    _require_completed(jobs, "training", target, LINEAGE_TAGS, "run train first")
    never_again = "the test rows may have been read, so it is never run again"
    name = _complete(
        jobs,
        "evaluation",
        target,
        owner,
        LINEAGE_TAGS,
        f"{never_again}; ask the owner",
        f"{never_again}; run publish, which publishes its result if it stored one",
    )
    _register_evaluation(jobs, name, target.lineage)


def _require_ended_unfinished(
    jobs: Jobs, name: str, lineage: Lineage, missing: str, again: str, completed: str
) -> None:
    """Refuse unless job name ended Failed or Canceled, so it will never write its output."""
    job = jobs.get(name)
    if job is None:
        raise DriverRefused(f"{name} was never submitted; {missing}")
    _check_tags(name, job, lineage, LINEAGE_TAGS)
    if job.status in ACTIVE:
        raise DriverRefused(f"{name} is still {_status(job)}; wait for it with {again}")
    if job.status == COMPLETED:
        raise DriverRefused(f"{name} completed, so {completed}")
    if job.status not in ENDED_UNFINISHED:
        raise DriverRefused(f"{name} ended {_status(job)}; ask the owner")


def publish(jobs: Jobs, target: Target, owner: Owner) -> None:
    """Publish the result a failed evaluation job stored, then register it (#78).

    Only after the evaluation job ended Failed or Canceled, and, for attempt N above 1, only after
    attempt N-1 did too. So no two jobs ever write a result for the same winner at once. For
    example, if `fraud-test-3f2a…` failed when MLflow was down after the test, `run publish` runs
    `fraud-publish-3f2a…-1`; if that one failed as well, `run publish --attempt 2` runs the next.
    """
    lineage, attempt = target.lineage, target.attempt
    _require_completed(jobs, "training", target, LINEAGE_TAGS, "run train first")
    _require_ended_unfinished(
        jobs,
        job_names(lineage)["evaluation"],
        lineage,
        "run evaluate",
        "run evaluate",
        "run evaluate registers its own output",
    )
    if attempt > 1:
        previous = f"run publish --attempt {attempt - 1}"
        _require_ended_unfinished(
            jobs,
            job_names(lineage, attempt - 1)["publication"],
            lineage,
            f"{previous} first",
            previous,
            f"{previous} registers its output",
        )
    name = _complete(
        jobs,
        "publication",
        target,
        owner,
        LINEAGE_TAGS,
        "it read no test rows; ask the owner",
        "it read no test rows; its log says why, and once the cause is fixed,"
        f" run publish --attempt {attempt + 1}",
    )
    _register_evaluation(jobs, name, lineage)


def _register_evaluation(jobs: Jobs, name: str, lineage: Lineage) -> None:
    """Download job name's evaluation output, check it, and register it as `fraud-detection`."""
    with tempfile.TemporaryDirectory() as scratch:
        downloaded = jobs.download(name, "evaluation", Path(scratch))
        checked = _checked_copy(downloaded, Path(scratch) / "checked")
        tags = model_tags(checked, lineage)
        register_model(jobs, tags, checked / BUNDLE_FOLDER)


def _checked_copy(downloaded: Path, checked: Path) -> Path:
    """Copy only the evaluation record and the bundle's files, to check and then upload.

    The SDK leaves out of an upload any file that a `.amlignore` or `.gitignore` in the folder
    names, so the downloaded folder could upload less than was checked. This copy holds nothing
    else, so the model is exactly the files that were checked.
    """
    try:
        copy_files(downloaded, checked, (EVALUATION_NAME,))
        copy_files(downloaded / BUNDLE_FOLDER, checked / BUNDLE_FOLDER, BUNDLE_FILES)
    except RunRefused:
        raise _refuse_record("the evaluation output does not hold its bundle's files") from None
    return checked


def _refuse_record(problem: str) -> DriverRefused:
    return DriverRefused(f"{EVALUATION_NAME}: {problem}; ask the owner")


def model_tags(folder: Path, lineage: Lineage) -> dict[str, str]:
    """The registered model's tags, from a downloaded evaluation, after loading its bundle.

    Storage is writable by any job, so every value is checked against its expected shape, and the
    bundle must load with these tags: each one names a file in it, for example `model_sha256` the
    checkpoint. The driver then uploads this checked copy, so the model is what was checked.
    `mlflow_run_id`, the run that holds the test report, is checked but is not a tag (D-104).
    """
    record = read_json(Path(folder) / EVALUATION_NAME)
    keys = {
        "format",
        "fingerprint",
        "lineage",
        "run_id",
        "approach",
        "model_version",
        "model_sha256",
        "transform_id",
        "score_kind",
        "threshold",
        "replay_plan_id",
        "reused",
        "mlflow_run_id",
    }
    if not isinstance(record, dict) or set(record) != keys:
        raise _refuse_record("it does not hold the expected fields")
    if record["format"] != EVALUATION_FORMAT or record["lineage"] != lineage.to_json():
        raise _refuse_record("it is not this commit's evaluation of the pinned split")
    if not isinstance(record["mlflow_run_id"], str) or not _MLFLOW_RUN_ID.fullmatch(
        record["mlflow_run_id"]
    ):
        raise _refuse_record("its mlflow_run_id is not an MLflow run ID")
    run_id, model_version = record["run_id"], record["model_version"]
    if run_id not in RUN_IDS or planned(run_id).stage != "repeat":
        raise _refuse_record("its winner is not a planned repeat run")
    prefix, _, short = str(model_version).rpartition("-")
    if prefix != run_id or not _HEX12.fullmatch(short):
        raise _refuse_record("its model version is not of the form <run ID>-<12 hex>")
    for key in ("fingerprint", "model_sha256", "transform_id", "replay_plan_id"):
        if not isinstance(record[key], str) or not _HEX64.fullmatch(record[key]):
            raise _refuse_record(f"its {key} is not 64 hexadecimal characters")
    if record["model_sha256"][:12] != short:
        raise _refuse_record("its checkpoint digest does not match its model version")
    threshold = record["threshold"]
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, float)
        or not math.isfinite(threshold)
    ):
        raise _refuse_record("its threshold is not a finite number")
    tags = scoring_tags(record)
    load_scoring_model(Path(folder) / BUNDLE_FOLDER, tags)
    return {**tags, "replay_plan_id": record["replay_plan_id"]}


def register_model(jobs: Jobs, tags: Mapping[str, str], bundle: Path) -> str:
    """Upload the checked bundle as a new version of `fraud-detection`, once per winner.

    Listing the versions and creating one are two calls, so two commands at once, for example
    `run publish` in two terminals, can each find none and each create one (#113). So the driver
    lists again after it creates, or fails to. If this winner then has more than one version, it
    stops and names them all. Every later command does too, until the owner archives all but one.
    Azure ML numbers versions in order, so if it gives this command version 3 after the first list
    showed version 1, version 2 is another command's. If version 2 isn't listed yet, the driver
    stops and names it too, rather than trust a list that is late. That assumes Azure ML lists
    versions in number order: a version below the first list's highest isn't looked for. It leaves
    out a version for this winner only once Azure ML lists it as archived. A failed create gives
    no version number to check, so after one the driver asks the user to wait and run again.
    """
    # Listed first, so a version created after this list has a higher number than any it shows.
    listed = jobs.models(MODEL_NAME, view="all")
    before = {version for version, _ in listed}
    found = _winner_versions(jobs.models(MODEL_NAME), tags)
    if len(found) > 1:
        raise _several_versions(found)
    # The checks after the create skip this winner's versions in the first list, so each must be
    # the active one, which is reused, or archived. The active list can be late too.
    hidden = _winner_versions(listed, tags).keys() - found.keys()
    if hidden:
        hidden -= {version for version, _ in jobs.models(MODEL_NAME, view="archived")}
    if hidden:
        one = len(hidden) == 1
        raise DriverRefused(
            f"{MODEL_NAME} lists {'version' if one else 'versions'} {_named(hidden)} for this"
            " winner, but not as active or archived yet; wait a minute, then run again"
        )
    if found:
        ((version, existing),) = found.items()
        if any(existing.get(key) != value for key, value in tags.items()):
            raise DriverRefused(
                f"{MODEL_NAME} has a version for this winner with other tags; ask the owner"
            )
        print(f"model {MODEL_NAME} version {version}: reused")
        return version
    description = (
        f"The frozen winner of split {tags['split_id'][:12]}, tested once on held-out data (#25)."
        " Load it with fraud_detection.pipelines.evaluate.load_scoring_model(bundle, tags), where"
        " tags are this version's tags; it refuses a bundle that differs from them."
    )
    try:
        version = jobs.register_model(MODEL_NAME, bundle, dict(tags), description)
    except Exception as error:
        # Azure ML can store the version and then fail, for example while it marks the upload done,
        # so a version another command created at the same time is named here too. The failure
        # gives no version number, so a version listed late can't be ruled out.
        try:
            after = jobs.models(MODEL_NAME, view="all")
        except Exception:
            raise AzureCallFailed(
                f"registering {MODEL_NAME} failed ({type(error).__name__}), and listing its"
                " versions again failed too, so run again to check that this winner has one version"
            ) from None
        new = _winner_versions(after, tags).keys() - before
        if len(new) > 1:
            raise _several_versions(new) from None
        raise AzureCallFailed(
            f"registering {MODEL_NAME} failed ({type(error).__name__}), but it may have stored a"
            " version anyway, and Azure ML can list a version late, so wait a minute, then run"
            " again to check that this winner has one version"
        ) from None
    print(f"model {MODEL_NAME} version {version}: created")
    try:
        after = jobs.models(MODEL_NAME, view="all")
    except Exception as error:
        raise AzureCallFailed(
            f"{MODEL_NAME} version {version} was created, but listing its versions again failed"
            f" ({type(error).__name__}), so run again to check that this winner has one version"
        ) from None
    versions = {*(_winner_versions(after, tags).keys() - before), version}
    if len(versions) > 1:
        raise _several_versions(versions)
    unlisted = _unlisted(before, version, {number for number, _ in after})
    if unlisted:
        one = len(unlisted) == 1
        raise DriverRefused(
            f"{MODEL_NAME} version {version} was created, but"
            f" {'version' if one else 'versions'} {_named(unlisted)} {'is' if one else 'are'} not"
            f" listed yet; another command made {'it' if one else 'them'}, maybe for this winner"
            " too, so wait a minute, then run again"
        )
    return version


def _winner_versions(
    listed: Iterable[tuple[str, dict[str, str]]], tags: Mapping[str, str]
) -> dict[str, dict[str, str]]:
    """The listed versions with this winner's fingerprint, and their tags."""
    return {
        version: existing
        for version, existing in listed
        if existing.get("fingerprint") == tags["fingerprint"]
    }


_VERSION_NUMBER = re.compile(r"[0-9]{1,18}")


def _unlisted(before: Iterable[str], version: str, listed: Iterable[str]) -> list[str]:
    """The numbers Azure ML gave out after the first list and before `version` but doesn't list.

    Only the first three: a version typed in by hand, such as 20240101, can make the range long.
    """
    if not _VERSION_NUMBER.fullmatch(version):
        return []
    known = {int(old) for old in [*before, *listed] if _VERSION_NUMBER.fullmatch(old)}
    first = max((int(old) for old in before if _VERSION_NUMBER.fullmatch(old)), default=0) + 1
    missing = (str(number) for number in range(first, int(version)) if number not in known)
    return list(itertools.islice(missing, 3))


def _several_versions(versions: Iterable[str]) -> DriverRefused:
    return DriverRefused(
        f"{MODEL_NAME} has more than one version for this winner: {_named(versions)}; ask the"
        " owner which one to keep, archive the others, then run again"
    )


def _named(versions: Iterable[str]) -> str:
    """For example `2, 3 and 10`: shorter first, so numbered versions read in order."""
    named = sorted(versions, key=lambda version: (len(version), version))
    return named[0] if len(named) == 1 else f"{', '.join(named[:-1])} and {named[-1]}"
