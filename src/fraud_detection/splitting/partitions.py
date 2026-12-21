"""Read the frozen split. Training code gets train and validation; test rows are read only to score.

`load_manifest` trusts a manifest only when its recomputed ID is the pinned `FROZEN_SPLIT_ID`, and
then checks the split's own guardrails again: the method this code writes, no review reasons or
problems, every checked cross-partition count 0, and the share and fraud-row limits. Each partition
file is then checked against the SHA-256 and size that manifest gives it before any row is returned.
`read_training_partitions` reads train and validation and refuses any folder that holds `test.csv`.
Test rows are read only inside `evaluate_held_out_test`, after the ranking and scorer are checked,
and scored once through `selection.evaluate_winner_on_test`. Only these two make a `PartitionData`,
so rows of another partition can't be relabelled as train and fitted.

These are guard rails against mistakes, not access control: any code that can read the test folder
can read the file itself. Which folders each Azure ML job mounts keeps honest jobs away from test,
but mounts too stop mistakes, not reads or writes (README, "Reading the split").
"""

import csv
import hashlib
import io
import json
import math
import os
import re
import stat
from array import array
from collections.abc import Mapping
from dataclasses import InitVar, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from fraud_detection.ingestion.validation import _NUMBER
from fraud_detection.selection import (
    FinalistRanking,
    PartitionRows,
    Scorer,
    TestResult,
    evaluate_winner_on_test,
)
from fraud_detection.splitting.split import (
    CROSS_PARTITION_CHECKS,
    CROSS_PARTITION_REPORTS,
    FROZEN_SPLIT_ID,
    MANIFEST_FORMAT,
    MANIFEST_NAME,
    PARTITION_COLUMNS,
    ROLES,
    _review_reasons,
    folders_overlap,
    manifest_digest,
    records_sha256,
    split_method,
)

MAX_MANIFEST_BYTES = 1 << 20
FEATURES = len(PARTITION_COLUMNS) - 2
_TIME = PARTITION_COLUMNS.index("Time") - 1
_HEX64 = re.compile(r"[0-9a-f]{64}")
_ROW_ID = re.compile(r"0|[1-9][0-9]{0,18}")
_INT64_MAX = 2**63 - 1
# Only this module holds it, so only load_manifest, the split reader (`_read_partition`) and
# evaluate_held_out_test issue their results.
_ISSUE = object()


class SplitRefused(ValueError):
    """The manifest or a partition is not the pinned frozen split, or a request breaks its rules."""


def _is_hex64(value: object) -> bool:
    return isinstance(value, str) and _HEX64.fullmatch(value) is not None


def _is_count(value: object, *, minimum: int = 0) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _is_zero(value: object) -> bool:
    return _is_count(value) and value == 0


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _read_bounded(path: Path, *, limit: int, size: int | None = None) -> bytes:
    """Read a regular file of at most limit bytes, or of exactly size bytes, through one open."""
    name = path.name
    # O_NOFOLLOW refuses a symlink in place of the file, and O_NONBLOCK keeps a FIFO from blocking.
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError:
        raise SplitRefused(f"{name}: cannot be opened as a regular file") from None
    # The checks use the descriptor that is then read. They come before fdopen, which fails on a
    # folder.
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise SplitRefused(f"{name}: not a regular file")
        if size is not None and info.st_size != size:
            raise SplitRefused(f"{name}: its size is not the one in the manifest")
        if info.st_size > limit:
            raise SplitRefused(f"{name}: larger than {limit} bytes")
    except BaseException:
        os.close(descriptor)
        raise
    with os.fdopen(descriptor, "rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit or (size is not None and len(data) != size):
        raise SplitRefused(f"{name}: changed while it was read")
    return data


def _refuse_constant(name: str) -> float:
    raise ValueError("not a finite number")


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("not a finite number")
    return value


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("a key is repeated")
    return result


@dataclass(frozen=True)
class PartitionEntry:
    """What the trusted manifest says one partition file holds."""

    role: str
    file: str
    rows: int
    fraud_rows: int
    records_sha256: str
    file_sha256: str
    file_size_bytes: int


@dataclass(frozen=True)
class SplitManifest:
    """A manifest whose ID is the expected one. Only `load_manifest` issues one."""

    split_id: str
    folder: Path
    entries: Mapping[str, PartitionEntry]
    _issued_by: InitVar[object] = None

    def __post_init__(self, _issued_by: object) -> None:
        if _issued_by is not _ISSUE:
            raise ValueError("a SplitManifest is issued only by load_manifest")


def _entry(role: str, value: object) -> PartitionEntry:
    if not isinstance(value, dict):
        raise SplitRefused(f"{MANIFEST_NAME}: partition {role} is not an object")
    rows, fraud = value.get("rows"), value.get("fraud_rows")
    checks = (
        _is_count(rows, minimum=1),
        _is_count(fraud) and isinstance(rows, int) and fraud <= rows,
        _is_hex64(value.get("records_sha256")),
        value.get("file") == f"{role}.csv",
        _is_hex64(value.get("file_sha256")),
        _is_count(value.get("file_size_bytes"), minimum=1),
    )
    if not all(checks):
        raise SplitRefused(f"{MANIFEST_NAME}: partition {role} has a missing or invalid field")
    return PartitionEntry(
        role=role,
        file=value["file"],
        rows=rows,
        fraud_rows=fraud,
        records_sha256=value["records_sha256"],
        file_sha256=value["file_sha256"],
        file_size_bytes=value["file_size_bytes"],
    )


def _check_guardrails(
    manifest: Mapping[str, Any], entries: Mapping[str, PartitionEntry], total: int
) -> None:
    """Refuse a manifest the split would not have frozen under this code's rules."""
    if _canonical(manifest.get("method")) != _canonical(split_method()):
        raise SplitRefused(f"{MANIFEST_NAME}: its method is not the one this code writes")
    if (
        manifest.get("review") != []
        or manifest.get("problems") != []
        or not _is_zero(manifest.get("problem_count"))
    ):
        raise SplitRefused(f"{MANIFEST_NAME}: it lists review reasons or problems")
    cross = manifest.get("cross_partition")
    # A frozen split has exactly the counts `split._cross_partition` writes: each checked one 0,
    # and each reported one any count.
    if (
        not isinstance(cross, dict)
        or set(cross) != {*CROSS_PARTITION_CHECKS, *CROSS_PARTITION_REPORTS}
        or not all(_is_zero(cross[key]) for key in CROSS_PARTITION_CHECKS)
        or not all(_is_count(cross[key]) for key in CROSS_PARTITION_REPORTS)
    ):
        raise SplitRefused(
            f"{MANIFEST_NAME}: cross_partition must hold its four counts, its three checked"
            " counts 0"
        )
    counts = {}
    for role, entry in entries.items():
        legitimate = manifest["partitions"][role].get("legitimate_rows")
        if not _is_count(legitimate) or legitimate != entry.rows - entry.fraud_rows:
            raise SplitRefused(
                f"{MANIFEST_NAME}: partition {role}: legitimate_rows is not rows minus fraud_rows"
            )
        counts[role] = {
            "rows": entry.rows,
            "fraud_rows": entry.fraud_rows,
            "legitimate_rows": legitimate,
        }
    if reasons := _review_reasons(counts, total):
        raise SplitRefused(f"{MANIFEST_NAME}: breaks the split's guardrails: {'; '.join(reasons)}")


def load_manifest(folder: Path, *, split_id: str | None = FROZEN_SPLIT_ID) -> SplitManifest:
    """Read `manifest.json` from folder, and trust it only if it is the frozen split split_id.

    The default is the ID pinned in code; while none is pinned, a call without split_id refuses
    every manifest. A manifest with the right ID is still refused unless it keeps the split's
    guardrails: the method this code writes, no review reasons or problems, every checked
    cross-partition count 0, consistent counts, each share within its limit, fraud in train and
    enough of it in validation and test, and legitimate rows in every partition. This catches a
    split made under other rules or by other code; it does not vouch for a forged one, so callers
    still pass the pinned ID.
    """
    if split_id is None:
        raise SplitRefused(
            "no split ID is pinned in FROZEN_SPLIT_ID yet, so no split can be trusted"
        )
    if not _is_hex64(split_id):
        raise ValueError("split_id must be 64 lowercase hexadecimal characters")
    folder = Path(folder)
    data = _read_bounded(folder / MANIFEST_NAME, limit=MAX_MANIFEST_BYTES)
    try:
        manifest = json.loads(
            data.decode("utf-8"),
            parse_constant=_refuse_constant,
            parse_float=_finite_float,
            object_pairs_hook=_unique_keys,
        )
    except (ValueError, RecursionError):
        raise SplitRefused(f"{MANIFEST_NAME}: not valid JSON of finite numbers") from None
    if not isinstance(manifest, dict) or not _is_hex64(manifest.get("split_id")):
        raise SplitRefused(f"{MANIFEST_NAME}: no valid split_id")
    try:
        digest = manifest_digest(manifest)
    except (ValueError, RecursionError):
        raise SplitRefused(f"{MANIFEST_NAME}: not valid JSON of finite numbers") from None
    if digest != manifest["split_id"]:
        raise SplitRefused(f"{MANIFEST_NAME}: its content does not match its split_id")
    if manifest["split_id"] != split_id:
        raise SplitRefused(f"{MANIFEST_NAME}: this is not the expected split")
    if manifest.get("format") != MANIFEST_FORMAT or manifest.get("status") != "frozen":
        raise SplitRefused(f"{MANIFEST_NAME}: not a frozen split of format {MANIFEST_FORMAT}")
    partitions, source = manifest.get("partitions"), manifest.get("source")
    if not isinstance(partitions, dict) or set(partitions) != set(ROLES):
        raise SplitRefused(f"{MANIFEST_NAME}: needs exactly the partitions {', '.join(ROLES)}")
    entries = {role: _entry(role, partitions[role]) for role in ROLES}
    total = sum(entry.rows for entry in entries.values())
    if not isinstance(source, dict) or not _is_count(source.get("rows")) or source["rows"] != total:
        raise SplitRefused(f"{MANIFEST_NAME}: the partitions do not add up to the source rows")
    _check_guardrails(manifest, entries, total)
    return SplitManifest(
        split_id=split_id,
        folder=folder,
        entries=MappingProxyType(entries),
        _issued_by=_ISSUE,
    )


def _frozen_array(values: array, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
    # Backed by an immutable bytes object, so the array cannot be made writable again.
    return np.frombuffer(values.tobytes(), dtype=dtype).reshape(shape)


@dataclass(frozen=True, eq=False)
class PartitionData:
    """One partition's rows in file order: IDs, the 30 feature values, and labels (1 for fraud).

    Features are in `synthetic.FEATURE_COLUMNS` order, Time first. The arrays the reader returns are
    read-only.

    Only the split reader issues one, inside `read_training_partitions` and
    `evaluate_held_out_test`, so validation or test rows relabelled as train, for example with
    `dataclasses.replace(validation, role="train")`, or rows built by hand, are refused when the
    object is made. A copy or an unpickled object keeps the role it was read with, though `deepcopy`
    and pickle give writable arrays.
    """

    role: str
    split_id: str
    row_ids: np.ndarray
    features: np.ndarray
    labels: np.ndarray
    _issued_by: InitVar[object] = None

    def __post_init__(self, _issued_by: object) -> None:
        if _issued_by is not _ISSUE:
            raise ValueError(
                "a PartitionData is issued only by read_training_partitions and "
                "evaluate_held_out_test"
            )

    @property
    def rows(self) -> int:
        return int(self.row_ids.size)

    def rows_record(self) -> PartitionRows:
        """The `selection.PartitionRows` record of validation or test, for scoring."""
        if self.role == "train":
            raise ValueError("only validation and test are scored, so train has no rows record")
        return PartitionRows(
            partition=self.role, split=self.split_id, row_ids=self.row_ids, labels=self.labels
        )


def _read_partition(manifest: SplitManifest, role: str, folder: Path) -> PartitionData:
    entry = manifest.entries[role]
    name = entry.file
    data = _read_bounded(
        Path(folder) / name, limit=entry.file_size_bytes, size=entry.file_size_bytes
    )
    if hashlib.sha256(data).hexdigest() != entry.file_sha256:
        raise SplitRefused(f"{name}: does not match the manifest's SHA-256")
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError:
        raise SplitRefused(f"{name}: not ASCII") from None
    ids, values, labels = array("q"), array("d"), bytearray()
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    try:
        if next(reader, None) != list(PARTITION_COLUMNS):
            raise SplitRefused(f"{name}: the header is not the partition columns")
        for number, row in enumerate(reader, start=1):
            if len(row) != len(PARTITION_COLUMNS):
                raise SplitRefused(f"{name}: row {number} has {len(row)} fields")
            if not _ROW_ID.fullmatch(row[0]) or int(row[0]) > _INT64_MAX:
                raise SplitRefused(f"{name}: row {number}, column row_id: not a row ID")
            row_id = int(row[0])
            if ids and row_id <= ids[-1]:
                raise SplitRefused(f"{name}: row {number}: row IDs are not increasing")
            for column, cell in zip(PARTITION_COLUMNS[1:-1], row[1:-1], strict=True):
                value = float(cell) if _NUMBER.fullmatch(cell) else math.nan
                if not math.isfinite(value):
                    raise SplitRefused(
                        f"{name}: row {number}, column {column}: not a finite number"
                    )
                values.append(value)
            if row[-1] not in ("0", "1"):
                raise SplitRefused(f"{name}: row {number}, column Class: label is not 0 or 1")
            ids.append(row_id)
            labels.append(int(row[-1]))
    except csv.Error:
        raise SplitRefused(f"{name}: not a valid CSV file") from None
    if len(ids) != entry.rows or labels.count(1) != entry.fraud_rows:
        raise SplitRefused(f"{name}: its row or fraud count is not the manifest's")
    if records_sha256(ids, bytes(labels)) != entry.records_sha256:
        raise SplitRefused(f"{name}: its row IDs and labels are not the manifest's")
    return PartitionData(
        role=role,
        split_id=manifest.split_id,
        row_ids=_frozen_array(ids, "<i8", (len(ids),)),
        features=_frozen_array(values, "<f8", (len(ids), FEATURES)),
        labels=np.frombuffer(bytes(labels), dtype=np.uint8),
        _issued_by=_ISSUE,
    )


@dataclass(frozen=True)
class TrainingPartitions:
    train: PartitionData
    validation: PartitionData


def _check_manifest(manifest: object) -> SplitManifest:
    if not isinstance(manifest, SplitManifest):
        raise TypeError("manifest must come from load_manifest")
    return manifest


def read_training_partitions(
    manifest: SplitManifest, *, train_folder: Path, validation_folder: Path
) -> TrainingPartitions:
    """Read train and validation for training and model selection. Test is never read here.

    The two folders and the manifest's folder must be different, none inside another, and none
    may hold `test.csv`.
    """
    manifest = _check_manifest(manifest)
    folders = (Path(train_folder), Path(validation_folder), manifest.folder)
    if folders_overlap(folders):
        raise SplitRefused(
            "the train, validation and manifest folders must be different, none inside another"
        )
    for folder in folders:
        if os.path.lexists(folder / "test.csv") or os.path.lexists(folder / ".test.csv.partial"):
            raise SplitRefused("a folder given for training holds test.csv")
    train = _read_partition(manifest, "train", folders[0])
    validation = _read_partition(manifest, "validation", folders[1])
    if train.features[:, _TIME].max() >= validation.features[:, _TIME].min():
        raise SplitRefused("train must end before validation starts")
    if np.intersect1d(train.row_ids, validation.row_ids).size:
        raise SplitRefused("train and validation share a row ID")
    return TrainingPartitions(train=train, validation=validation)


@dataclass(frozen=True, eq=False)
class HeldOutEvaluation:
    """The winner scored once on the test rows of the frozen split, with the rows that were scored.

    Only `evaluate_held_out_test` issues one, so `test` is always the verified test partition that
    produced `result`.
    """

    result: TestResult
    test: PartitionData
    _issued_by: InitVar[object] = None

    def __post_init__(self, _issued_by: object) -> None:
        if _issued_by is not _ISSUE:
            raise ValueError("a HeldOutEvaluation is issued only by evaluate_held_out_test")
        if self.result.test_rows != self.test.rows_record():
            raise ValueError("the result must be of these test rows")

    @property
    def split_id(self) -> str:
        return self.test.split_id


def evaluate_held_out_test(
    manifest: SplitManifest, test_folder: Path, *, ranking: FinalistRanking, scorer: Scorer
) -> HeldOutEvaluation:
    """Score the winner's median checkpoint once on this split's test rows at its frozen threshold.

    Before `test.csv` is opened, the ranking's validation record (row IDs and labels) must be this
    split's, and the scorer must carry the winner's median model version and score kind. Neither
    check can see which features the ranking scored or which checkpoint the scorer loaded.
    """
    manifest = _check_manifest(manifest)
    if not isinstance(ranking, FinalistRanking):
        raise TypeError("the test step takes a FinalistRanking")
    if not isinstance(scorer, Scorer):
        raise TypeError("scorer must be a Scorer")
    frozen = ranking.winner.median_run
    validation = frozen.validation_rows
    if (
        validation.split != manifest.split_id
        or validation.sha256 != manifest.entries["validation"].records_sha256
    ):
        raise SplitRefused("the ranking was not built on this split's validation rows")
    if (scorer.model_version, scorer.score_kind) != (frozen.model_version, frozen.score_kind):
        raise SplitRefused("only the winner's median checkpoint may be scored on test")
    test = _read_partition(manifest, "test", Path(test_folder))
    # A view, so a scorer that reshapes its input can't change the rows that replay reads.
    result = evaluate_winner_on_test(
        ranking,
        scorer=scorer,
        features=test.features.view(),
        feature_row_ids=test.row_ids,
        rows=test.rows_record(),
    )
    return HeldOutEvaluation(result=result, test=test, _issued_by=_ISSUE)
