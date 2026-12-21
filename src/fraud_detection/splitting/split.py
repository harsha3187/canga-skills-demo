"""Cut the verified Kaggle file by time into train, validation and test, and freeze the result.

Every row with the same `Time` lands in one partition, and the two cuts are placed as near
60/20/20 by row count as those groups allow. Duplicated rows are kept and counted, and groups of
identical inputs with different labels are reported. Rows whose inputs match apart from `Time` are
kept too, and only counted, inside each partition and across partitions. The partitions are
published only when the split is frozen; otherwise only the manifest is written, saying why it needs
review.

The file is checked as a private local copy against the pinned digest, so the bytes split are the
bytes verified. Outputs from an earlier run are removed first, each output appears under its final
name only once it is complete, and on an unexpected error every output is removed. Only the
standard library is used, so the component's environment is Python alone.
"""

import bisect
import contextlib
import csv
import hashlib
import json
import os
import shutil
import stat
import struct
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import accumulate, combinations
from pathlib import Path
from typing import Any

from fraud_detection.ingestion.source import (
    ASSET_NAME,
    ASSET_VERSION,
    COLUMNS,
    FILE_NAME,
    KAGGLE_HANDLE,
    KAGGLE_V3,
    KAGGLE_V3_SHA256,
    ExpectedDataset,
)
from fraud_detection.ingestion.validation import (
    ChecksumMismatch,
    ValidationReport,
    _row_key,
    validate_csv,
    verified_copy,
)

ROLES = ("train", "validation", "test")
TARGET_PERCENT = {"train": 60, "validation": 20, "test": 20}
MAX_SHARE_DEVIATION_PERCENT = 1
MIN_EVALUATION_FRAUD_ROWS = 50
MANIFEST_NAME = "manifest.json"
MANIFEST_FORMAT = 1
MAX_LISTED_ROW_IDS = 100
MAX_SOURCE_BYTES = 1 << 30
PARTITION_COLUMNS = ("row_id", *COLUMNS)
# The split ID of the frozen split of the pinned version 3 file. It stays None until a person who
# has pinned KAGGLE_V3_SHA256 runs this command on the verified file and pins the printed `split:`
# value here through a reviewed change. Loaders refuse every split while it is None. The ID hashes
# every manifest key but `split_id`, including the method text and warning wording, so it depends on
# this code too: a change to what the manifest holds, such as a new count, gives a new ID to pin.
# While an old ID is pinned, a run prints the ID of a failed manifest, not the new one: re-pin by
# running with this set back to None (README, "Pin the split ID second").
FROZEN_SPLIT_ID: str | None = None

OUTPUT_CONFLICT = (
    "the four output folders must be different, none inside another, and none holding --data"
)
# The cross-partition counts that fail the split unless each is 0.
CROSS_PARTITION_CHECKS = ("shared_times", "duplicate_groups", "conflicting_label_groups")
# Cross-partition counts that are only reported, whatever their value (#62). Any other count fails
# the split unless it is 0.
CROSS_PARTITION_REPORTS = ("same_inputs_other_time_groups",)
_TIME = COLUMNS.index("Time")


class SplitError(Exception):
    """No three-way chronological cut exists."""


class OutputConflict(ValueError):
    """Two output folders are the same or one holds another, or one holds the input."""


@dataclass(frozen=True)
class Cuts:
    """Rows before `validation_start` train, rows before `test_start` validate, the rest test."""

    validation_start: float
    test_start: float

    def role(self, time: float) -> int:
        """The index in ROLES of the partition a row with this time belongs to."""
        if time < self.validation_start:
            return 0
        return 1 if time < self.test_start else 2


@dataclass(frozen=True)
class SplitResult:
    manifest: dict[str, Any]

    @property
    def status(self) -> str:
        """`frozen`, `needs_review` or `failed`."""
        return str(self.manifest["status"])


def _deviation(rows: int, percent: int, total: int) -> int:
    """How far rows is from percent of total. A share within one point has a deviation <= total."""
    return abs(100 * rows - percent * total)


def choose_cuts(times: Sequence[float]) -> Cuts:
    """Place both cuts between distinct times, as near 60/20/20 by row count as possible.

    Of all pairs of cuts, this returns the one whose largest share deviation is smallest; a tie goes
    to the earlier validation cut, then the earlier test cut.
    """
    counts = Counter(times)
    distinct = sorted(counts)
    if len(distinct) < 3:
        raise SplitError("fewer than three distinct Time values, so no three-way cut exists")
    total = len(times)
    # before[i] rows have a time up to distinct[i]. A cut after group i starts the next
    # partition at distinct[i + 1], so the last possible cut is after group len(distinct) - 2.
    before = list(accumulate(counts[time] for time in distinct))
    last = len(distinct) - 2

    def worst(i: int, k: int) -> int:
        train, validation = before[i], before[k] - before[i]
        return max(
            _deviation(train, TARGET_PERCENT["train"], total),
            _deviation(validation, TARGET_PERCENT["validation"], total),
            _deviation(total - before[k], TARGET_PERCENT["test"], total),
        )

    # For a given validation cut, the validation and test deviations trade off around the point
    # halfway between it and the last row, so the best test cut is next to that point.
    smallest = 100 * total
    for i in range(last):
        halfway = bisect.bisect_left(before, (before[i] + total + 1) // 2, i + 1, last + 1)
        for k in (halfway - 1, halfway):
            if i < k <= last:
                smallest = min(smallest, worst(i, k))
    # Then the earliest pair within that deviation. For a validation cut, the earliest test cut
    # worth trying gives validation its smallest allowed size and test its largest. Any later
    # test cut only makes validation larger and test smaller, so if that one is too far off, all
    # later ones are as well.
    for i in range(last):
        if _deviation(before[i], TARGET_PERCENT["train"], total) > smallest:
            continue
        floor = max(
            100 * before[i] + TARGET_PERCENT["validation"] * total - smallest,
            (100 - TARGET_PERCENT["test"]) * total - smallest,
        )
        k = bisect.bisect_left(before, -(-floor // 100), i + 1, last + 1)
        if k <= last and worst(i, k) <= smallest:
            return Cuts(validation_start=distinct[i + 1], test_start=distinct[k + 1])
    raise AssertionError("the best pair of cuts was not found again")


def folders_overlap(folders: Iterable[Path]) -> bool:
    """Whether any two of the folders are the same, or one is inside another."""
    resolved = [Path(folder).resolve() for folder in folders]
    return any(
        first.is_relative_to(second) or second.is_relative_to(first)
        for first, second in combinations(resolved, 2)
    )


def check_output_folders(source: Path, folders: Iterable[Path]) -> None:
    """Refuse output folders that coincide or nest, or that hold the input file or a link to it."""
    folders = list(folders)
    if folders_overlap(folders):
        raise OutputConflict(OUTPUT_CONFLICT)
    source = Path(source)
    # A link in an output folder would be cleared even when its target is elsewhere.
    places = (source.resolve(), source.parent.resolve() / source.name)
    resolved = [Path(folder).resolve() for folder in folders]
    if any(place.is_relative_to(folder) for place in places for folder in resolved):
        raise OutputConflict(OUTPUT_CONFLICT)


def split_method() -> dict[str, Any]:
    """The manifest's `method` block: the rules this code splits by."""
    return {
        "order_column": "Time",
        "time_groups_kept_whole": True,
        "target_percent": dict(TARGET_PERCENT),
        "max_share_deviation_percent": MAX_SHARE_DEVIATION_PERCENT,
        "min_evaluation_fraud_rows": MIN_EVALUATION_FRAUD_ROWS,
        "row_id": "0-based position of the data row in the verified source file",
    }


def manifest_digest(manifest: Mapping[str, Any]) -> str:
    """SHA-256 of the manifest's canonical JSON, leaving out its own `split_id`."""
    body = {key: value for key, value in manifest.items() if key != "split_id"}
    text = json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def records_sha256(row_ids: Sequence[int], labels: bytes) -> str:
    """The same digest as `selection.PartitionRows.sha256`: int64 IDs, then one byte per label."""
    digest = hashlib.sha256(struct.pack(f"<{len(row_ids)}q", *row_ids))
    digest.update(labels)
    return digest.hexdigest()


def _partial(path: Path) -> Path:
    return path.with_name(f".{path.name}.partial")


def _remove(paths: Iterable[Path]) -> None:
    """Remove each file that exists, trying every path before raising the first failure."""
    failure: OSError | None = None
    for path in paths:
        try:
            path.unlink()
        except (FileNotFoundError, NotADirectoryError):
            pass
        except OSError as error:
            failure = failure or error
    if failure is not None:
        raise failure


def _source_problem(source: Path) -> str | None:
    try:
        info = source.stat()
    except OSError:
        return "data: the input cannot be read"
    if not stat.S_ISREG(info.st_mode):
        return "data: the input is not a regular file"
    if info.st_size > MAX_SOURCE_BYTES:
        return f"data: the input is larger than {MAX_SOURCE_BYTES} bytes"
    return None


def _verified_local_copy(
    source: Path, temp: Path, pinned_sha256: str | None, problems: list[str]
) -> Path | None:
    if problem := _source_problem(source):
        problems.append(problem)
        return None
    if pinned_sha256 is None:
        problems.append(
            "data: refused until the version 3 SHA-256 is pinned in KAGGLE_V3_SHA256 through a"
            " reviewed change"
        )
        return None
    try:
        return verified_copy(
            source, temp / FILE_NAME, pinned_sha256=pinned_sha256, max_bytes=MAX_SOURCE_BYTES
        )
    except ChecksumMismatch:
        problems.append("data: the file does not match the pinned version 3 digest")
        return None


@dataclass(frozen=True)
class _Rows:
    """What the split needs from each data row, by row ID.

    `inputs` keys every column but `Class`. `untimed_inputs` also leaves out `Time`, so it keys V1
    to V28 and Amount: the inputs of the feature sets that drop raw `Time`.
    """

    times: list[float]
    labels: bytes
    inputs: list[bytes]
    untimed_inputs: list[bytes]


def _read_rows(path: Path) -> _Rows:
    times: list[float] = []
    labels = bytearray()
    inputs: list[bytes] = []
    untimed_inputs: list[bytes] = []
    with path.open(encoding="utf-8", newline="") as text:
        reader = csv.reader(text, strict=True)
        next(reader)
        for row in reader:
            values = [float(cell) for cell in row[:-1]]
            times.append(values[_TIME])
            labels.append(int(row[-1]))
            inputs.append(_row_key(values))
            untimed_inputs.append(_row_key(values[:_TIME] + values[_TIME + 1 :]))
    return _Rows(times, bytes(labels), inputs, untimed_inputs)


def _summarize(role: str, members: list[int], rows: _Rows, total: int) -> dict[str, Any]:
    labels = bytes(rows.labels[i] for i in members)
    fraud = labels.count(1)
    copies = Counter(rows.inputs[i] + bytes([rows.labels[i]]) for i in members)
    labels_by_input: dict[bytes, set[int]] = {}
    times_by_untimed_input: dict[bytes, set[float]] = {}
    for i in members:
        labels_by_input.setdefault(rows.inputs[i], set()).add(rows.labels[i])
        times_by_untimed_input.setdefault(rows.untimed_inputs[i], set()).add(rows.times[i])
    conflicting = {key for key, seen in labels_by_input.items() if len(seen) > 1}
    conflicting_ids = [i for i in members if rows.inputs[i] in conflicting]
    times = [rows.times[i] for i in members]
    return {
        "rows": len(members),
        "fraud_rows": fraud,
        "legitimate_rows": len(members) - fraud,
        "prevalence": fraud / len(members),
        "share": len(members) / total,
        "first_time": min(times),
        "last_time": max(times),
        "distinct_times": len(set(times)),
        "duplicate_rows": sum(count - 1 for count in copies.values()),
        "duplicate_groups": sum(1 for count in copies.values() if count > 1),
        "conflicting_label_groups": len(conflicting),
        "conflicting_label_rows": len(conflicting_ids),
        # Groups with the same V1 to V28 and Amount, whatever their label, at more than one Time.
        "same_inputs_other_time_groups": sum(
            1 for seen in times_by_untimed_input.values() if len(seen) > 1
        ),
        # Every consumer reads the manifest, so held-out rows are never named in it.
        "conflicting_row_ids": None if role == "test" else conflicting_ids[:MAX_LISTED_ROW_IDS],
        "records_sha256": records_sha256(members, labels),
        "file": f"{role}.csv",
        "file_sha256": None,
        "file_size_bytes": None,
    }


def _cross_partition(role_of: bytes, rows: _Rows) -> dict[str, int]:
    """Count times and inputs found in more than one partition.

    Each count in CROSS_PARTITION_CHECKS should be 0. `same_inputs_other_time_groups` counts groups
    with the same V1 to V28 and Amount, whatever their label, in two or more partitions. A `Time`
    group is never split, so their rows are at different times. It is only reported.
    """
    roles_by_time: dict[float, set[int]] = {}
    roles_by_copy: dict[bytes, set[int]] = {}
    roles_by_input: dict[bytes, set[int]] = {}
    labels_by_input: dict[bytes, set[int]] = {}
    roles_by_untimed_input: dict[bytes, set[int]] = {}
    for i, role in enumerate(role_of):
        key = rows.inputs[i]
        roles_by_time.setdefault(rows.times[i], set()).add(role)
        roles_by_copy.setdefault(key + bytes([rows.labels[i]]), set()).add(role)
        roles_by_input.setdefault(key, set()).add(role)
        labels_by_input.setdefault(key, set()).add(rows.labels[i])
        roles_by_untimed_input.setdefault(rows.untimed_inputs[i], set()).add(role)
    return {
        "shared_times": sum(1 for roles in roles_by_time.values() if len(roles) > 1),
        "duplicate_groups": sum(1 for roles in roles_by_copy.values() if len(roles) > 1),
        "conflicting_label_groups": sum(
            1
            for key, roles in roles_by_input.items()
            if len(roles) > 1 and len(labels_by_input[key]) > 1
        ),
        "same_inputs_other_time_groups": sum(
            1 for roles in roles_by_untimed_input.values() if len(roles) > 1
        ),
    }


def _review_reasons(partitions: Mapping[str, Mapping[str, Any]], total: int) -> list[str]:
    reasons = []
    for role in ROLES:
        partition = partitions[role]
        rows, fraud = partition["rows"], partition["fraud_rows"]
        target = TARGET_PERCENT[role]
        if _deviation(rows, target, total) > MAX_SHARE_DEVIATION_PERCENT * total:
            reasons.append(
                f"{role}: {rows / total:.2%} of rows, more than {MAX_SHARE_DEVIATION_PERCENT}"
                f" point from the {target}% target"
            )
        if role == "train" and not fraud:
            reasons.append("train: no fraud rows")
        elif role != "train" and fraud < MIN_EVALUATION_FRAUD_ROWS:
            reasons.append(
                f"{role}: {fraud} fraud rows, fewer than the {MIN_EVALUATION_FRAUD_ROWS} needed"
            )
        if not partition["legitimate_rows"]:
            reasons.append(f"{role}: no legitimate rows")
    return reasons


def _write_partitions(
    local: Path, paths: Mapping[str, Path], role_of: bytes
) -> dict[str, tuple[str, int]]:
    """Write each row's ID and original cells to its partition's partial file.

    Returns each file's digest and size. The caller renames the partial files once the split ID is
    accepted.
    """
    header = (",".join(PARTITION_COLUMNS) + "\n").encode("ascii")
    digests = {role: hashlib.sha256(header) for role in ROLES}
    sizes = dict.fromkeys(ROLES, len(header))
    with contextlib.ExitStack() as stack:
        writers = [stack.enter_context(_partial(paths[role]).open("wb")) for role in ROLES]
        for writer in writers:
            writer.write(header)
        with local.open(encoding="utf-8", newline="") as text:
            reader = csv.reader(text, strict=True)
            next(reader)
            written = 0
            for row_id, row in enumerate(reader):
                role = role_of[row_id]
                line = (f"{row_id}," + ",".join(row) + "\n").encode("ascii")
                writers[role].write(line)
                digests[ROLES[role]].update(line)
                sizes[ROLES[role]] += len(line)
                written += 1
        if written != len(role_of):
            raise OSError("the local copy changed between reads")
    return {role: (digests[role].hexdigest(), sizes[role]) for role in ROLES}


def _source_section(validation: ValidationReport | None) -> dict[str, Any]:
    checked = validation is not None
    return {
        "asset": ASSET_NAME,
        "asset_version": ASSET_VERSION,
        "handle": KAGGLE_HANDLE,
        "file": FILE_NAME,
        "sha256": validation.sha256 if checked else None,
        "size_bytes": validation.size_bytes if checked else None,
        "rows": validation.rows if checked else None,
        "fraud_rows": validation.fraud_rows if checked else None,
        "duplicate_rows": validation.duplicate_rows if checked else None,
        "duplicate_groups": validation.duplicate_groups if checked else None,
        "conflicting_label_groups": validation.conflicting_label_groups if checked else None,
        "conflicting_label_rows": validation.conflicting_label_rows if checked else None,
    }


def _publish_json(manifest: Mapping[str, Any], destination: Path) -> None:
    partial = _partial(destination)
    text = json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
    partial.write_text(text, encoding="utf-8")
    os.replace(partial, destination)


def split_dataset(
    source: Path,
    *,
    train_out: Path,
    validation_out: Path,
    test_out: Path,
    manifest_out: Path,
    expected: ExpectedDataset = KAGGLE_V3,
    pinned_sha256: str | None = KAGGLE_V3_SHA256,
    frozen_split_id: str | None = FROZEN_SPLIT_ID,
    workdir: Path | None = None,
) -> SplitResult:
    """Check, cut and publish the split. Always writes the manifest; partitions only when frozen.

    Before a split ID is pinned, a split that passes every check is frozen and its ID is the one to
    pin. Once one is pinned, a split with any other ID fails and publishes no partition. Raises
    OutputConflict, before touching anything, when the output folders overlap.
    """
    if expected.columns != COLUMNS:
        raise ValueError("the split needs the Kaggle columns")
    folders = {"train": train_out, "validation": validation_out, "test": test_out}
    check_output_folders(source, [*folders.values(), manifest_out])
    paths = {role: Path(folder) / f"{role}.csv" for role, folder in folders.items()}
    manifest_path = Path(manifest_out) / MANIFEST_NAME
    outputs = [
        path for final in (manifest_path, *paths.values()) for path in (final, _partial(final))
    ]
    # Earlier outputs go first, the manifest before the rest, so no old manifest outlives a run
    # that stops here, and a folder that cannot be made below never leaves an old file.
    _remove(outputs)
    for folder in (*folders.values(), manifest_out):
        Path(folder).mkdir(parents=True, exist_ok=True)

    temp = Path(tempfile.mkdtemp(prefix="split-", dir=workdir))
    try:
        problems: list[str] = []
        review: list[str] = []
        warnings: list[str] = []
        validation: ValidationReport | None = None
        cuts: Cuts | None = None
        partitions: dict[str, dict[str, Any]] | None = None
        cross: dict[str, int] | None = None
        local = _verified_local_copy(Path(source), temp, pinned_sha256, problems)
        if local is not None:
            validation = validate_csv(local, expected)
            problems.extend(validation.problems)
        if validation is not None and validation.passed:
            rows = _read_rows(local)
            try:
                cuts = choose_cuts(rows.times)
            except SplitError as error:
                problems.append(f"split: {error}")
        if cuts is not None:
            role_of = bytes(cuts.role(time) for time in rows.times)
            members: dict[str, list[int]] = {role: [] for role in ROLES}
            for row_id, role in enumerate(role_of):
                members[ROLES[role]].append(row_id)
            total = len(role_of)
            partitions = {role: _summarize(role, members[role], rows, total) for role in ROLES}
            cross = _cross_partition(role_of, rows)
            if any(count for key, count in cross.items() if key not in CROSS_PARTITION_REPORTS):
                problems.append("split: a time or an identical input is in two partitions")
            review = _review_reasons(partitions, total)
            for role in ROLES:
                if groups := partitions[role]["conflicting_label_groups"]:
                    warnings.append(
                        f"{role}: {groups} groups of identical inputs have conflicting labels"
                        f" ({partitions[role]['conflicting_label_rows']} rows); kept, flagged for"
                        " review"
                    )
            if groups := cross["same_inputs_other_time_groups"]:
                warnings.append(
                    f"cross_partition: {groups} groups of rows with the same V1 to V28 and Amount"
                    " at different times are in two or more partitions; kept, reported only"
                )

        hidden = validation.problem_count - len(validation.problems) if validation else 0
        status = "failed" if problems or hidden else "needs_review" if review else "frozen"
        if status == "frozen":
            for role, (digest, size) in _write_partitions(local, paths, role_of).items():
                partitions[role]["file_sha256"] = digest
                partitions[role]["file_size_bytes"] = size

        def build(status: str) -> dict[str, Any]:
            manifest: dict[str, Any] = {
                "format": MANIFEST_FORMAT,
                "status": status,
                "method": split_method(),
                "source": _source_section(validation),
                "cuts": None
                if cuts is None
                else {
                    "validation_start_time": cuts.validation_start,
                    "test_start_time": cuts.test_start,
                },
                "partitions": partitions,
                "cross_partition": cross,
                "review": review,
                "warnings": warnings,
                "problems": problems,
                "problem_count": len(problems) + hidden,
            }
            manifest["split_id"] = manifest_digest(manifest)
            return manifest

        manifest = build(status)
        if status == "frozen":
            if frozen_split_id is not None and manifest["split_id"] != frozen_split_id:
                problems.append(
                    f"split: this split's ID {manifest['split_id']} is not the pinned"
                    f" FROZEN_SPLIT_ID {frozen_split_id}"
                )
                for path in paths.values():
                    _partial(path).unlink()
                manifest = build("failed")
            else:
                for path in paths.values():
                    os.replace(_partial(path), path)
        _publish_json(manifest, manifest_path)
        return SplitResult(manifest)
    except BaseException:
        with contextlib.suppress(OSError):
            _remove(outputs)
        raise
    finally:
        shutil.rmtree(temp, ignore_errors=True)
