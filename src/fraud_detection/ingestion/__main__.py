"""Command line for the ingest component: `python -m fraud_detection.ingestion --help`.

Exit codes: 0 when every check passed, 1 when a check failed (the report says why), 2 for a bad
command line or an unexpected error. Output never quotes a file value or an exception's text.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

from fraud_detection.ingestion.ingest import REPORT_NAME, Fetch, ingest, kaggle_fetch
from fraud_detection.ingestion.source import (
    KAGGLE_HANDLE,
    KAGGLE_V3,
    KAGGLE_V3_SHA256,
    ExpectedDataset,
)

USAGE_ERROR = "error: invalid command line; run with --help\n"


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        # argparse's own message repeats the rejected value, which could be anything a caller sent.
        self.exit(2, USAGE_ERROR)


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="python -m fraud_detection.ingestion",
        description=f"Get Kaggle {KAGGLE_HANDLE} creditcard.csv, check it, and write the checked"
        " CSV and a JSON report (#19). Kaggle is used anonymously.",
    )
    parser.add_argument(
        "--source",
        required=True,
        choices=("kaggle", "staged"),
        help="kaggle downloads the pinned version; staged copies --staged-csv",
    )
    parser.add_argument(
        "--staged-csv", type=Path, help="the uploaded file; only with --source staged"
    )
    parser.add_argument("--data-out", type=Path, required=True, help="folder for creditcard.csv")
    parser.add_argument("--report-out", type=Path, required=True, help="folder for report.json")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    expected: ExpectedDataset = KAGGLE_V3,
    pinned_sha256: str | None = KAGGLE_V3_SHA256,
    fetch: Fetch = kaggle_fetch,
) -> int:
    args = build_parser().parse_args(argv)
    if (args.source == "staged") != (args.staged_csv is not None):
        print(
            "error: --staged-csv is required with --source staged, and only there", file=sys.stderr
        )
        return 2
    try:
        result = ingest(
            args.source,
            data_out=args.data_out,
            report_out=args.report_out,
            staged_csv=args.staged_csv,
            expected=expected,
            pinned_sha256=pinned_sha256,
            fetch=fetch,
        )
    except Exception as error:
        print(f"error: unexpected {type(error).__name__}; details are hidden", file=sys.stderr)
        return 2

    report = result.report
    file, counts, duplicates = report["file"], report["counts"], report["duplicates"]
    print(f"source: {report['source']['mode']} ({KAGGLE_HANDLE})")
    print(f"license: {report['source']['license']}")
    if file["sha256"] is not None:
        print(f"sha256: {file['sha256']} ({file['size_bytes']} bytes)")
        print(
            f"rows: {counts['rows']} of {counts['expected_rows']} expected;"
            f" fraud rows: {counts['fraud_rows']} of {counts['expected_fraud_rows']} expected"
        )
        print(
            f"duplicate rows: {duplicates['duplicate_rows']}; conflicting label groups:"
            f" {duplicates['conflicting_label_groups']} (kept, not dropped)"
        )
    for warning in report["warnings"]:
        print(f"warning: {warning}")
    for problem in report["problems"]:
        print(f"error: {problem}", file=sys.stderr)
    hidden = report["problem_count"] - len(report["problems"])
    if hidden > 0:
        print(f"error: {hidden} more problems not listed", file=sys.stderr)
    print(f"report: {args.report_out / REPORT_NAME}")
    print(f"result: {'passed' if result.passed else 'failed'}")
    return 0 if result.passed else 1


if __name__ == "__main__":
    sys.exit(main())
