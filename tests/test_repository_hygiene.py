"""Check that data, trained models and credentials stay out of Git.

Only rules in the repository's .gitignore files count, so a rule in someone's global or per-clone
excludes cannot make these tests pass on one machine and fail on another.
"""

import os
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# Each secret, credential, data and model rule in .gitignore ignores at least one path here that no
# other rule ignores, so deleting any of those rules fails a test.
MUST_BE_IGNORED = (
    # Secrets and credentials
    ".env",
    ".env.local",
    ".azure/config",
    ".azureml/config.json",
    ".azureml/workspace.yaml",
    "config.json",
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
    # Data
    "data/creditcard.csv",
    "data/raw/transactions.json",
    "creditcard.csv",
    "creditcardfraud.zip",
    "transactions.parquet",
    "features.npy",
    "features.npz",
    # Experiment runs and trained models
    "mlruns/0/meta.yaml",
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
    "model.pt",
    "model.pth",
    "model.ckpt",
    "model.onnx",
    "model.safetensors",
    "transform.pkl",
    "transform.pickle",
    "scaler.joblib",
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
)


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
