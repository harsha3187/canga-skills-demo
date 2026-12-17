"""Check that data, trained models and credentials stay out of Git.

Only rules in the repository's .gitignore files count, so a rule in someone's global or per-clone
excludes cannot make these tests pass on one machine and fail on another.
"""

import os
import re
import subprocess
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
    "creditcard.csv",
    "creditcardfraud.zip",
    "components/data/creditcard.csv",
    "src/fraud_detection/data/creditcardfraud.zip",
    "transactions.parquet",
    "features.npy",
    "features.npz",
    # Experiment runs and trained models
    "mlruns/0/meta.yaml",
    "components/train/mlruns/0/meta.yaml",
    "mlartifacts/1/model/MLmodel",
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
