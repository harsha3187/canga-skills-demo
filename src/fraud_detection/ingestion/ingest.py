"""The component's work: get creditcard.csv, check it, and publish it with a report only on a pass.

The file is checked as a private local copy, so the bytes that pass are the bytes published.
Outputs from an earlier run are removed first, and each output appears under its final name only
once it is complete. On an unexpected error it tries to remove every output, but it stops at the
first one it can't delete, so an earlier run's outputs may stay.
"""

import contextlib
import json
import os
import shutil
import stat
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from fraud_detection.ingestion.source import (
    ATTRIBUTION,
    FILE_NAME,
    KAGGLE_HANDLE,
    KAGGLE_V3,
    KAGGLE_V3_SHA256,
    KAGGLE_VERSION,
    LICENSE,
    LISTED_SIZE_BYTES,
    SOURCE_URL,
    ExpectedDataset,
)
from fraud_detection.ingestion.validation import ValidationReport, validate_csv

REPORT_NAME = "report.json"
Mode = Literal["kaggle", "staged"]
Fetch = Callable[..., str]

_ARCHIVES = ((b"PK\x03\x04", "a zip archive"), (b"\x1f\x8b", "a gzip file"))


def kaggle_fetch(handle: str, *, path: str, output_dir: str) -> str:
    """Download one file with KaggleHub, anonymously. D-34: no credential is ever passed."""
    import kagglehub

    return kagglehub.dataset_download(handle, path=path, output_dir=output_dir)


@dataclass(frozen=True)
class IngestResult:
    report: dict[str, Any]
    csv_path: Path | None

    @property
    def passed(self) -> bool:
        return bool(self.report["passed"])


def _partial(path: Path) -> Path:
    return path.with_name(f".{path.name}.partial")


def _is_regular_file(path: Path) -> bool:
    try:
        return stat.S_ISREG(path.lstat().st_mode)
    except OSError:
        return False


def _archive_problem(path: Path, mode: Mode) -> str | None:
    with path.open("rb") as stream:
        start = stream.read(4)
    kind = next((kind for magic, kind in _ARCHIVES if start.startswith(magic)), None)
    if kind is None:
        return None
    hint = f"; upload the extracted {FILE_NAME}" if mode == "staged" else ""
    return f"{mode}: the file is {kind}, not an uncompressed CSV{hint}"


def _obtain(
    mode: Mode, staged_csv: Path | None, temp: Path, fetch: Fetch, problems: list[str]
) -> Path | None:
    """Put a private copy of the file under temp and return it, or add a problem and return None."""
    if mode == "kaggle":
        try:
            found = Path(fetch(KAGGLE_HANDLE, path=FILE_NAME, output_dir=str(temp / "download")))
        except Exception as error:
            # Only the kind of failure is shown; the text could quote a URL or a local path.
            problems.append(
                f"kaggle: download failed ({type(error).__name__}); if Kaggle now asks for sign-in,"
                " use the staged route"
            )
            return None
        if not _is_regular_file(found):
            problems.append(f"kaggle: the download did not produce a regular {FILE_NAME} file")
            return None
        return found

    assert staged_csv is not None
    if not _is_regular_file(staged_csv):
        problems.append("staged: the staged input is not a regular file")
        return None
    local = temp / FILE_NAME
    try:
        shutil.copyfile(staged_csv, local)
    except OSError as error:
        # Free a partial copy first, so a full disk can still take the report. Only the kind of
        # failure is shown; the text could quote a mount path.
        with contextlib.suppress(OSError):
            local.unlink(missing_ok=True)
        problems.append(f"staged: could not copy the staged file ({type(error).__name__})")
        return None
    return local


def _build_report(
    mode: Mode,
    validation: ValidationReport | None,
    expected: ExpectedDataset,
    pinned_sha256: str | None,
    problems: list[str],
    warnings: list[str],
) -> dict[str, Any]:
    checked = validation is not None
    problem_count = len(problems) + (validation.problem_count if checked else 0)
    return {
        "passed": checked and problem_count == 0,
        "source": {
            "mode": mode,
            "handle": KAGGLE_HANDLE,
            "version": KAGGLE_VERSION,
            "file": FILE_NAME,
            "url": SOURCE_URL,
            "license": LICENSE,
            "attribution": ATTRIBUTION,
        },
        "file": {
            "sha256": validation.sha256 if checked else None,
            "size_bytes": validation.size_bytes if checked else None,
            "listed_size_bytes": LISTED_SIZE_BYTES,
            "pinned_sha256": pinned_sha256,
        },
        "counts": {
            "rows": validation.rows if checked else None,
            "fraud_rows": validation.fraud_rows if checked else None,
            "legitimate_rows": validation.legitimate_rows if checked else None,
            "expected_rows": expected.rows,
            "expected_fraud_rows": expected.fraud_rows,
        },
        "duplicates": {
            "duplicate_rows": validation.duplicate_rows if checked else None,
            "duplicate_groups": validation.duplicate_groups if checked else None,
            "conflicting_label_groups": validation.conflicting_label_groups if checked else None,
            "conflicting_label_rows": validation.conflicting_label_rows if checked else None,
        },
        "problems": [*problems, *(validation.problems if checked else ())],
        "problem_count": problem_count,
        "warnings": warnings,
    }


def _publish_file(source: Path, destination: Path, size_bytes: int) -> None:
    partial = _partial(destination)
    shutil.copyfile(source, partial)
    if partial.stat().st_size != size_bytes:
        raise OSError("the published copy has a different size from the checked file")
    os.replace(partial, destination)


def _publish_json(report: dict[str, Any], destination: Path) -> None:
    partial = _partial(destination)
    partial.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(partial, destination)


def ingest(
    mode: Mode,
    *,
    data_out: Path,
    report_out: Path,
    staged_csv: Path | None = None,
    expected: ExpectedDataset = KAGGLE_V3,
    pinned_sha256: str | None = KAGGLE_V3_SHA256,
    fetch: Fetch = kaggle_fetch,
    workdir: Path | None = None,
) -> IngestResult:
    """Get, check and publish creditcard.csv. Writes the report on a pass and on every failed check,
    including a failed download or staged copy; the CSV only on a pass. An unexpected error, such as
    an output folder that can't be written, writes no fresh report, tries to remove every output,
    and is raised. Removal stops at the first output it can't delete, so an earlier run's outputs
    may stay."""
    if mode not in ("kaggle", "staged"):
        raise ValueError("mode must be kaggle or staged")
    if (mode == "staged") != (staged_csv is not None):
        raise ValueError("staged_csv is required in staged mode, and only there")

    csv_path = data_out / FILE_NAME
    report_path = report_out / REPORT_NAME
    outputs = (csv_path, _partial(csv_path), report_path, _partial(report_path))
    # Earlier outputs go first, so a folder that cannot be made below never leaves an old CSV.
    for path in outputs:
        with contextlib.suppress(FileNotFoundError, NotADirectoryError):
            path.unlink()
    data_out.mkdir(parents=True, exist_ok=True)
    report_out.mkdir(parents=True, exist_ok=True)

    temp = Path(tempfile.mkdtemp(prefix="ingest-", dir=workdir))
    try:
        problems: list[str] = []
        warnings: list[str] = []
        local: Path | None = None
        validation: ValidationReport | None = None
        if mode == "staged" and pinned_sha256 is None:
            problems.append(
                "staged: refused until the version 3 SHA-256 is pinned in KAGGLE_V3_SHA256"
                " through a reviewed change"
            )
        else:
            local = _obtain(mode, staged_csv, temp, fetch, problems)
        if local is not None and (problem := _archive_problem(local, mode)):
            problems.append(problem)
        elif local is not None:
            validation = validate_csv(local, expected)
            if pinned_sha256 is None:
                warnings.append(
                    f"sha256: no digest is pinned yet. Compare {validation.sha256} with your own"
                    " download of version 3, then pin it in KAGGLE_V3_SHA256 through a reviewed"
                    " change"
                )
            elif validation.sha256 != pinned_sha256.lower():
                problems.append("sha256: the file does not match the pinned version 3 digest")
            if validation.size_bytes != LISTED_SIZE_BYTES:
                warnings.append(
                    f"size: {validation.size_bytes} bytes, but Kaggle lists {LISTED_SIZE_BYTES}"
                )

        report = _build_report(mode, validation, expected, pinned_sha256, problems, warnings)
        if report["passed"] and local is not None and validation is not None:
            _publish_file(local, csv_path, validation.size_bytes)
        _publish_json(report, report_path)
        return IngestResult(report, csv_path if report["passed"] else None)
    except BaseException:
        for path in outputs:
            path.unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(temp, ignore_errors=True)
