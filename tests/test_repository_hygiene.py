"""Check that data, trained models and credentials stay out of Git, and out of the code that
components upload to Azure ML, and that ruff reads the source that Git keeps.

Only rules in the repository's .gitignore files count, so a rule in someone's global or per-clone
excludes cannot make these tests pass on one machine and fail on another.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from pathlib import Path

import pytest

from fraud_detection.workspace.config import DEFAULT_PRIVATE_PATH, RENDER_DIR

REPO_ROOT = Path(__file__).resolve().parents[1]

# Each secret, credential, data and model rule in .gitignore ignores at least one path here that no
# other rule ignores, so deleting any of those rules fails a test. The nested paths show that data,
# models and credentials stay ignored inside source folders too.
MUST_BE_IGNORED = (
    # Secrets and credentials
    ".env",
    ".env.local",
    ".azure/config",
    ".azureml/config.json",
    ".azureml/workspace.yaml",
    ".azureml/private.toml",
    ".azureml/rendered/target.json",
    "azureml/private.toml",
    "azureml/private.local.toml",
    "azureml/rendered/workspace.yml",
    "config.json",
    "notebooks/config.json",
    ".kaggle/access_token",
    ".kaggle/profile.yaml",
    "kaggle.json",
    "access_token",
    "server.pem",
    "server.key",
    "client.pfx",
    "client.p12",
    # Tool folders made by make check. uv, and Python 3.13 or later, also write a .gitignore inside
    # them, so these rules are a backup.
    ".venv/bin/python",
    ".tools/bin/uv",
    "build/lib/fraud_detection/__init__.py",
    "dist/fraud_detection-0.1.0-py3-none-any.whl",
    # Data
    "data/creditcard.csv",
    "data/raw/transactions.json",
    "data/transactions.json",
    "creditcard.csv",
    "creditcardfraud.zip",
    "components/data/creditcard.csv",
    "src/fraud_detection/data/creditcardfraud.zip",
    "transactions.parquet",
    "features.npy",
    "features.npz",
    # Rows converted to another format, or compressed, inside a nested data/ folder
    "components/data/raw/transactions.json",
    "components/data/train.tsv",
    "components/data/train.jsonl",
    "components/data/train.ndjson",
    "components/data/train.feather",
    "components/data/train.arrow",
    "components/data/train.orc",
    "components/data/train.avro",
    "components/data/train.xls",
    "components/data/train.xlsx",
    "components/data/train.hdf5",
    "src/fraud_detection/data/creditcard.csv.gz",
    "src/fraud_detection/data/creditcard.csv.bz2",
    "src/fraud_detection/data/creditcard.csv.xz",
    "src/fraud_detection/data/creditcard.csv.zst",
    "src/fraud_detection/data/creditcardfraud.7z",
    "src/fraud_detection/data/creditcardfraud.tar",
    "src/fraud_detection/data/creditcardfraud.tgz",
    # Experiment runs and trained models
    "mlruns/0/meta.yaml",
    "components/train/mlruns/0/meta.yaml",
    "mlartifacts/1/model/MLmodel",
    "notebooks/mlartifacts/1/model/MLmodel",
    "mlflow.db",
    "mlflow.db-journal",
    "mlflow.db-wal",
    "mlflow.db-shm",
    "runs.sqlite",
    "runs.sqlite-wal",
    "runs.sqlite3",
    "runs.sqlite3-wal",
    "outputs/metrics.json",
    "artifacts/report.html",
    "checkpoints/epoch-1.bin",
    "components/train/outputs/metrics.json",
    "downloads/artifacts/user_logs/std_log.txt",
    "downloads/named-outputs/model/MLmodel",
    "downloads/hd-artifacts/trial-1/std_log.txt",
    "components/train/checkpoints/epoch-1.tar",
    "components/train/checkpoints/metadata.json",
    "model.pt",
    "model.pt2",
    "model.pth",
    "pytorch_model.bin",
    "model.h5",
    "model.ckpt",
    "model.onnx",
    "model.safetensors",
    "transform.pkl",
    "transform.pickle",
    "scaler.joblib",
    "feature_transform.json",
    "components/train/feature_transform.json",
    ".feature_transform.json.k3x9q2.partial",
    "components/train/.feature_transform.json.k3x9q2.partial",
    "replay_plan.json",
    "components/evaluate/replay_plan.json",
    ".creditcard.csv.k3x9q2.partial",
    "components/split/.train.csv.partial",
    ".manifest.json.partial",
)

# Git must not ignore these paths, and ruff must lint and format-check each Python file among them,
# so CI never passes source that ruff didn't read.
MUST_BE_COMMITTABLE = (
    ".env.example",
    ".python-version",
    "pyproject.toml",
    "uv.lock",
    "tools/uv-requirements.in",
    "tools/uv-requirements.txt",
    "src/fraud_detection/synthetic.py",
    "tests/test_synthetic.py",
    "azureml/workspace.toml",
    "azureml/private.example.toml",
    "src/fraud_detection/workspace/config.py",
    # Source folders named like a folder that is ignored only at the top of the repo
    "components/data/component.yml",
    "src/fraud_detection/data/__init__.py",
    "src/fraud_detection/build/__init__.py",
    "src/fraud_detection/dist/__init__.py",
)

# A subscription or tenant ID is a GUID. Only the all-zero GUID and the synthetic one used in tests
# may appear in tracked files.
GUID_RE = re.compile(rb"[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}")
ALLOWED_GUIDS = {
    b"00000000-0000-0000-0000-000000000000",
    b"11111111-2222-3333-4444-555555555555",
}

# Paths inside a component's code folder that its upload must leave out, one for each pattern #59
# names. Every path in MUST_BE_IGNORED that .gitignore ignores there, at the top or inside the
# package, must be left out too. The driver's Git check refuses all of them, but the rules still
# keep them out of an upload made some other way.
MUST_NOT_BE_UPLOADED = (
    ".env",
    "fraud_detection/.env.local",
    ".env.production",
    "kaggle.json",
    "fraud_detection/ingestion/kaggle.json",
    ".kaggle/access_token",
    "access_token",
    "config.json",
    "fraud_detection/workspace/config.json",
    "server.pem",
    "server.key",
    "fraud_detection/k3x9q2.key",
    "client.pfx",
    "out/creditcard.csv",
    "fraud_detection/data/creditcard.csv",
    "fraud_detection/__pycache__/synthetic.cpython-312.pyc",
    # Editor files that hold a copy of a secret
    ".kaggle.json.swp",
    "fraud_detection/workspace/.config.json.swp",
    ".vscode/launch.json",
    # A Git folder that `git init` made inside the package, which Git itself never lists
    "fraud_detection/.git/config",
)
NESTED_IN = ("", "fraud_detection/")

# Rules in an upload ignore file may use only letters, digits, _ . - and /, a * on its own or a **
# that is a whole part of the path, and [...] sets of letters and digits. The SDK and Git match such
# rules alike, apart from the two cases _left_out_of_upload names; they differ on others too. For
# example, the SDK trims a leading space and Git doesn't, the SDK stops the upload on [z-a] while
# Git matches nothing, and only Git lets src/***/a.py match.
_RULE_PART = r"(?:\*\*|(?:[A-Za-z0-9_.-]|\*(?!\*)|\[[A-Za-z0-9]+\])+)"
PLAIN_RULE_RE = re.compile(rf"/?{_RULE_PART}(?:/{_RULE_PART})*/?")


def _git(*args: str, ok_codes: tuple[int, ...] = (0,)) -> str:
    command = ["git", "-c", f"core.excludesFile={os.devnull}", *args]
    result = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    if result.returncode not in ok_codes:
        pytest.fail(f"{' '.join(command)} exited {result.returncode}: {result.stderr.strip()}")
    return result.stdout


def _rule_for(path: str) -> tuple[str, str]:
    """Return the source file and pattern of the rule that decides path; both are empty if none."""
    output = _git(
        "check-ignore", "--no-index", "--verbose", "--non-matching", "--", path, ok_codes=(0, 1)
    )
    rule, _, reported_path = output.rstrip("\n").partition("\t")
    assert reported_path == path, output
    source, _line, pattern = rule.split(":", 2)
    return source, pattern


def _ignored_by_gitignore(path: str) -> bool:
    source, pattern = _rule_for(path)
    return Path(source).name == ".gitignore" and not pattern.startswith("!")


def _ignored(paths: Iterable[str], cwd: Path = REPO_ROOT) -> set[str]:
    """Return the paths that a .gitignore file in the repository at cwd ignores, in one git call.

    Matching is case-sensitive, as in the Azure ML SDK, even on a checkout that ignores case.
    """
    command = ["git", "-c", f"core.excludesFile={os.devnull}", "-c", "core.ignoreCase=false"]
    command += ["check-ignore", "--no-index", "--verbose", "--non-matching", "--stdin", "-z"]
    result = subprocess.run(
        command,
        cwd=cwd,
        input="".join(f"{path}\0" for path in paths),
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode not in (0, 1):
        pytest.fail(f"{' '.join(command)} exited {result.returncode}: {result.stderr.strip()}")
    # Each path is reported as four fields: source, line number, pattern and path.
    fields = result.stdout.split("\0")[:-1]
    return {
        path
        for source, _line, pattern, path in zip(*[iter(fields)] * 4, strict=True)
        if Path(source).name == ".gitignore" and not pattern.startswith("!")
    }


def _upload_ignore_file(folder: Path) -> Path | None:
    """Return the file the Azure ML SDK reads to leave files out of an upload of folder.

    It reads .amlignore, or .gitignore when there is none, at the top of the folder only.
    """
    for name in (".amlignore", ".gitignore"):
        if (folder / name).is_file():
            return folder / name
    return None


def _rules(ignore_file: Path) -> list[str]:
    lines = ignore_file.read_text(encoding="utf-8").splitlines()
    return [line for line in lines if line.strip() and not line.startswith("#")]


def _left_out_of_upload(ignore_file: Path, paths: Iterable[str], scratch: Path) -> set[str]:
    """Return the paths, relative to the uploaded folder, that ignore_file leaves out.

    The SDK matches each file against every rule in Git's syntax, and the last match decides. For
    plain rules (PLAIN_RULE_RE) Git agrees, so Git decides here, in an empty repository with no
    other rules. Git and the SDK (azure-ai-ml 1.36.0) still differ in two ways that the committed
    rules leave open:

    - The SDK matches case-sensitively, so *.csv doesn't leave out DATA.CSV. On a checkout that
      ignores case, the default on macOS and Windows, Git would, so _ignored turns that off (#82).
    - The SDK builds each rule into a regular expression whose "." doesn't match a line break, so
      a rule such as .env matches nothing below a folder whose name holds one. Git leaves out
      odd<line break>dir/.env and odd<line break>dir/__pycache__/a.pyc; the SDK uploads both
      (#85). A line break in a file's own name doesn't matter. Below a folder a rule left out, it
      doesn't for 1.36.0, which skips that folder, but 1.35.2 checks each file, so it uploads
      __pycache__/odd<line break>dir/x.csv.

    So the paths checked here hold no line break. The workflow driver refuses both kinds of file
    before it uploads (`driver.clean_commit`), and the README says to upload src/ only through
    commands that run that check.
    """
    subprocess.run(
        ["git", "init", "--quiet", "--template=", str(scratch)], check=True, capture_output=True
    )
    shutil.copyfile(ignore_file, scratch / ".gitignore")
    return _ignored(paths, cwd=scratch)


def _ruff_reports(args: list[str], repo: Path, home: Path) -> set[str]:
    """Return the files that ruff, run with args on the repository at repo, reports a problem in.

    Ruff also skips the files that the user's global Git excludes ignore, so HOME and
    XDG_CONFIG_HOME point at home, an empty folder. A missing ruff reports no file.
    """
    env = {**os.environ, "HOME": str(home), "XDG_CONFIG_HOME": str(home)}
    command = [
        sys.executable,
        "-I",
        "-m",
        "ruff",
        *args,
        "--no-cache",
        "--output-format",
        "concise",
    ]
    result = subprocess.run(
        [*command, "."], cwd=repo, env=env, capture_output=True, text=True, check=False
    )
    if result.returncode not in (0, 1):
        pytest.fail(f"{' '.join(command)} exited {result.returncode}: {result.stderr.strip()}")
    found = re.findall(r"^(.+?):\d+:\d+: ", result.stdout, flags=re.MULTILINE)
    return {Path(path).as_posix() for path in found}


@pytest.fixture(scope="module")
def code_folders(read_component_yaml):
    """Every folder a component uploads as its code, relative to the repository."""
    folders = set()
    for path in REPO_ROOT.glob("components/*/component.yml"):
        code = read_component_yaml(path).get("code")
        if code:
            folders.add((path.parent / code).resolve().relative_to(REPO_ROOT).as_posix())
    assert folders
    return sorted(folders)


def test_no_tracked_file_is_ignored():
    tracked_and_ignored = _git(
        "ls-files", "--cached", "--ignored", "--exclude-per-directory=.gitignore"
    )

    assert tracked_and_ignored == ""


@pytest.mark.parametrize("path", MUST_BE_IGNORED)
def test_gitignore_ignores(path):
    assert _ignored_by_gitignore(path)


@pytest.mark.parametrize("path", MUST_BE_COMMITTABLE)
def test_gitignore_does_not_ignore(path):
    assert not _ignored_by_gitignore(path)


def test_ruff_lints_and_format_checks_committable_python(tmp_path):
    # `make lint` runs ruff on the whole checkout. Run it the same way on a scratch repository with
    # the project's settings and .gitignore, a badly written copy of each committable Python file,
    # and a build output in the top-level dist/, which .gitignore ignores.
    repo, home = tmp_path / "repo", tmp_path / "home"
    home.mkdir()
    subprocess.run(
        ["git", "init", "--quiet", "--template=", str(repo)], check=True, capture_output=True
    )
    for name in ("pyproject.toml", ".gitignore"):
        shutil.copyfile(REPO_ROOT / name, repo / name)
    committable = {path for path in MUST_BE_COMMITTABLE if path.endswith(".py")}
    for path in [*committable, "dist/fraud_detection/__init__.py"]:
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text("import os\nx=1\n", encoding="utf-8")

    assert _ruff_reports(["check"], repo, home) == committable
    assert _ruff_reports(["format", "--check"], repo, home) == committable


def test_workspace_tool_writes_private_files_where_gitignore_ignores_them():
    paths = [DEFAULT_PRIVATE_PATH] + [
        RENDER_DIR / name for name in ("workspace.yml", "compute.yml", "target.json")
    ]
    assert all(_ignored_by_gitignore(path.as_posix()) for path in paths)


def test_no_tracked_file_holds_a_real_guid():
    found = {}
    for name in _git("ls-files", "-z").split("\0"):
        path = REPO_ROOT / name
        if not name or path.is_symlink() or not path.is_file():
            continue
        guids = {match.lower() for match in GUID_RE.findall(path.read_bytes())} - ALLOWED_GUIDS
        if guids:
            found[name] = len(guids)

    # Only file names and counts are reported, never the GUIDs themselves.
    assert found == {}


def test_every_uploaded_code_folder_has_an_ignore_file_of_plain_rules(code_folders):
    problems = {}
    for folder in code_folders:
        ignore_file = _upload_ignore_file(REPO_ROOT / folder)
        if ignore_file is None:
            problems[folder] = "has no .amlignore or .gitignore"
            continue
        odd = [rule for rule in _rules(ignore_file) if not PLAIN_RULE_RE.fullmatch(rule)]
        if odd:
            problems[folder] = odd

    assert problems == {}


def test_upload_ignore_files_copy_every_gitignore_rule_that_applies_at_any_depth(code_folders):
    # A rule applies at any depth when it starts with "**/", or has no "/" but a trailing one;
    # "!" rules add nothing.
    anywhere = {
        rule
        for rule in _rules(REPO_ROOT / ".gitignore")
        if not rule.startswith("!") and (rule.startswith("**/") or "/" not in rule.rstrip("/"))
    }
    problems = {}
    for folder in code_folders:
        ignore_file = _upload_ignore_file(REPO_ROOT / folder)
        if ignore_file is None:
            continue
        missing = anywhere - set(_rules(ignore_file))
        if missing:
            problems[folder] = sorted(missing)

    assert problems == {}


def test_uploads_leave_out_secrets_data_and_models(code_folders, tmp_path):
    problems = {}
    for folder in code_folders:
        ignore_file = _upload_ignore_file(REPO_ROOT / folder)
        if ignore_file is None:
            continue
        nested = {prefix + path for path in MUST_BE_IGNORED for prefix in NESTED_IN}
        gitignored = _ignored(f"{folder}/{path}" for path in nested)
        required = set(MUST_NOT_BE_UPLOADED) | {
            path for path in nested if f"{folder}/{path}" in gitignored
        }
        scratch = Path(tempfile.mkdtemp(dir=tmp_path))
        uploaded = required - _left_out_of_upload(ignore_file, required, scratch)
        if uploaded:
            problems[folder] = sorted(uploaded)

    assert problems == {}


def test_uploads_keep_every_tracked_file(code_folders, tmp_path):
    problems = {}
    for folder in code_folders:
        ignore_file = _upload_ignore_file(REPO_ROOT / folder)
        if ignore_file is None:
            continue
        names = _git("ls-files", "-z", "--", folder).split("\0")
        tracked = [name.removeprefix(f"{folder}/") for name in names if name]
        assert tracked
        scratch = Path(tempfile.mkdtemp(dir=tmp_path))
        left_out = _left_out_of_upload(ignore_file, tracked, scratch)
        if left_out:
            problems[folder] = sorted(left_out)

    assert problems == {}
