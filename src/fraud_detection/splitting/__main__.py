"""Command line for the split component: `python -m fraud_detection.splitting --help`.

Exit codes: 0 when the split is frozen, 1 when it needs review or failed (the manifest says why), 2
for a bad command line or an unexpected error. Output gives counts, the cut times and each
partition's Time range: it never quotes another file value or an exception's text.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

from fraud_detection.ingestion.source import KAGGLE_V3, KAGGLE_V3_SHA256, ExpectedDataset
from fraud_detection.splitting.split import (
    FROZEN_SPLIT_ID,
    MANIFEST_NAME,
    OUTPUT_CONFLICT,
    ROLES,
    OutputConflict,
    split_dataset,
)

USAGE_ERROR = "error: invalid command line; run with --help\n"
RESULT = {"frozen": "frozen", "needs_review": "needs review", "failed": "failed"}


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        # argparse's own message repeats the rejected value, which could be anything a caller sent.
        self.exit(2, USAGE_ERROR)


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="python -m fraud_detection.splitting",
        description="Check the registered creditcard.csv against the pinned digest, cut it by"
        " Time into train, validation and test (about 60/20/20, no Time value split), and write"
        " the three partitions and a manifest (#20). The partitions are written only when the"
        " split is frozen.",
    )
    parser.add_argument("--data", type=Path, required=True, help="the registered creditcard.csv")
    parser.add_argument("--train-out", type=Path, required=True, help="folder for train.csv")
    parser.add_argument(
        "--validation-out", type=Path, required=True, help="folder for validation.csv"
    )
    parser.add_argument("--test-out", type=Path, required=True, help="folder for test.csv")
    parser.add_argument(
        "--manifest-out", type=Path, required=True, help=f"folder for {MANIFEST_NAME}"
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    expected: ExpectedDataset = KAGGLE_V3,
    pinned_sha256: str | None = KAGGLE_V3_SHA256,
    frozen_split_id: str | None = FROZEN_SPLIT_ID,
) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = split_dataset(
            args.data,
            train_out=args.train_out,
            validation_out=args.validation_out,
            test_out=args.test_out,
            manifest_out=args.manifest_out,
            expected=expected,
            pinned_sha256=pinned_sha256,
            frozen_split_id=frozen_split_id,
        )
    except OutputConflict:
        print(f"error: {OUTPUT_CONFLICT}", file=sys.stderr)
        return 2
    except Exception as error:
        print(f"error: unexpected {type(error).__name__}; details are hidden", file=sys.stderr)
        return 2

    manifest = result.manifest
    source, cuts, partitions = manifest["source"], manifest["cuts"], manifest["partitions"]
    if source["sha256"] is not None:
        print(f"source: sha256 {source['sha256']} ({source['size_bytes']} bytes)")
        print(
            f"rows: {source['rows']}; fraud rows: {source['fraud_rows']}; duplicate rows:"
            f" {source['duplicate_rows']}; conflicting label groups:"
            f" {source['conflicting_label_groups']} (kept, not dropped)"
        )
    if cuts is not None:
        print(
            f"cuts: validation from Time {cuts['validation_start_time']},"
            f" test from Time {cuts['test_start_time']}"
        )
    if partitions is not None:
        for role in ROLES:
            partition = partitions[role]
            print(
                f"{role}: {partition['rows']} rows ({partition['share']:.2%}),"
                f" {partition['fraud_rows']} fraud ({partition['prevalence']:.4%}),"
                f" Time {partition['first_time']} to {partition['last_time']}"
            )
    for reason in manifest["review"]:
        print(f"review: {reason}")
    for warning in manifest["warnings"]:
        print(f"warning: {warning}")
    for problem in manifest["problems"]:
        print(f"error: {problem}", file=sys.stderr)
    hidden = manifest["problem_count"] - len(manifest["problems"])
    if hidden > 0:
        print(f"error: {hidden} more problems not listed", file=sys.stderr)
    print(f"split: {manifest['split_id']}")
    print(f"manifest: {MANIFEST_NAME} in --manifest-out")
    print(f"result: {RESULT[result.status]}")
    return 0 if result.status == "frozen" else 1


if __name__ == "__main__":
    sys.exit(main())
