"""Check a Kaggle-format CSV in one pass, and report what it holds without echoing its values.

The checksum covers exactly the bytes that were checked. Problems name a row number and a column,
never a cell value, a header name taken from the file, or an exception's text.
"""

import csv
import hashlib
import io
import math
import re
import struct
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from fraud_detection.ingestion.source import KAGGLE_V3, ExpectedDataset

MAX_MESSAGES = 20
# A real row is about 500 characters. A longer line cannot be valid, and the limit keeps a file
# without line breaks from being read into memory whole.
MAX_LINE_CHARS = 64 * 1024
_CHUNK_BYTES = 1024 * 1024
_NUMBER = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", re.ASCII)
_NON_FINITE = frozenset(
    sign + word for sign in ("", "+", "-") for word in ("nan", "inf", "infinity")
)
_LABELS = {"0": 0, "1": 1}


class ChecksumMismatch(Exception):
    """A file's SHA-256 is not the one it was registered or pinned with."""


@dataclass(frozen=True)
class ValidationReport:
    sha256: str
    size_bytes: int
    rows: int
    fraud_rows: int
    legitimate_rows: int
    duplicate_rows: int
    duplicate_groups: int
    conflicting_label_groups: int
    conflicting_label_rows: int
    problems: tuple[str, ...]
    problem_count: int

    @property
    def passed(self) -> bool:
        return self.problem_count == 0


class _HashingReader(io.RawIOBase):
    """Pass bytes through from a binary stream, feeding each one into SHA-256 and a byte count."""

    def __init__(self, stream: BinaryIO) -> None:
        self._stream = stream
        self._digest = hashlib.sha256()
        self.size = 0

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: memoryview) -> int:
        data = self._stream.read(len(buffer))
        if not data:
            return 0
        buffer[: len(data)] = data
        self._take(data)
        return len(data)

    def drain(self) -> None:
        while chunk := self._stream.read(_CHUNK_BYTES):
            self._take(chunk)

    def hexdigest(self) -> str:
        return self._digest.hexdigest()

    def _take(self, data: bytes) -> None:
        self._digest.update(data)
        self.size += len(data)


class _Problems:
    def __init__(self) -> None:
        self.messages: list[str] = []
        self.count = 0

    def add(self, message: str) -> None:
        self.count += 1
        if len(self.messages) < MAX_MESSAGES:
            self.messages.append(message)


class _LineTooLong(Exception):
    pass


class _StopReading(Exception):
    pass


def _lines(text: io.TextIOBase) -> Iterator[str]:
    while line := text.readline(MAX_LINE_CHARS):
        if len(line) >= MAX_LINE_CHARS and not line.endswith(("\n", "\r")):
            raise _LineTooLong
        yield line


def _cell_problem(cell: str) -> str | None:
    if not cell.strip():
        return "missing value"
    if _NUMBER.fullmatch(cell):
        return None if math.isfinite(float(cell)) else "non-finite value"
    if cell.strip().lower() in _NON_FINITE:
        return "non-finite value"
    return "not a number"


def _header_problem(header: list[str], columns: tuple[str, ...]) -> str | None:
    if tuple(header) == columns:
        return None
    missing = [name for name in columns if name not in header]
    unexpected = sum(1 for name in header if name not in columns)
    details = []
    if missing:
        details.append("missing " + ", ".join(missing))
    if unexpected:
        details.append(f"{unexpected} unexpected")
    if not missing and not unexpected:
        details.append("columns out of order or repeated")
    return f"header: does not match the expected {len(columns)} columns ({'; '.join(details)})"


def _row_key(values: list[float]) -> bytes:
    # Adding 0.0 turns -0.0 into 0.0, so numerically equal rows get the same key.
    packed = struct.pack(f"<{len(values)}d", *(value + 0.0 for value in values))
    return hashlib.blake2b(packed, digest_size=16).digest()


def validate_stream(stream: BinaryIO, expected: ExpectedDataset = KAGGLE_V3) -> ValidationReport:
    """Validate a CSV read from a binary stream, and hash every byte of the stream."""
    hashing = _HashingReader(stream)
    text = io.TextIOWrapper(
        io.BufferedReader(hashing), encoding="utf-8", errors="strict", newline=""
    )
    reader = csv.reader(_lines(text), strict=True)
    problems = _Problems()
    columns = expected.columns
    label_index = len(columns) - 1
    rows = fraud_rows = legitimate_rows = 0
    seen: Counter[bytes] = Counter()
    complete = False

    try:
        header = next(reader, None)
        if header is None:
            problems.add("header: file is empty")
            raise _StopReading
        if message := _header_problem(header, columns):
            problems.add(message)
            raise _StopReading

        for row in reader:
            rows += 1
            if rows > expected.rows:
                problems.add(f"rows: more than the expected {expected.rows}; reading stopped")
                raise _StopReading
            if len(row) != len(columns):
                problems.add(f"row {rows}: expected {len(columns)} fields, found {len(row)}")
                continue
            row_ok = True
            for name, cell in zip(columns[:label_index], row[:label_index], strict=True):
                if message := _cell_problem(cell):
                    problems.add(f"row {rows}, column {name}: {message}")
                    row_ok = False
            label = _LABELS.get(row[label_index])
            if label is None:
                problems.add(f"row {rows}, column {columns[label_index]}: label is not 0 or 1")
                continue
            if label:
                fraud_rows += 1
            else:
                legitimate_rows += 1
            if row_ok:
                features = [float(cell) for cell in row[:label_index]]
                seen[_row_key(features) + bytes([label])] += 1
        complete = True
    except _StopReading:
        pass
    except _LineTooLong:
        problems.add(
            f"row {rows + 1}: line longer than {MAX_LINE_CHARS} characters; reading stopped"
        )
    except UnicodeDecodeError:
        problems.add(f"row {rows + 1}: bytes are not valid UTF-8; reading stopped")
    except csv.Error:
        problems.add(f"row {rows + 1}: invalid CSV structure; reading stopped")
    finally:
        hashing.drain()
        text.detach()

    if complete:
        if rows != expected.rows:
            problems.add(f"rows: expected {expected.rows}, found {rows}")
        if fraud_rows != expected.fraud_rows:
            problems.add(f"fraud rows: expected {expected.fraud_rows}, found {fraud_rows}")

    duplicate_rows = sum(count - 1 for count in seen.values())
    duplicate_groups = sum(1 for count in seen.values() if count > 1)
    labels_by_input: dict[bytes, list[int]] = {}
    for key, count in seen.items():
        labels_by_input.setdefault(key[:-1], []).append(count)
    conflicting = [counts for counts in labels_by_input.values() if len(counts) > 1]

    return ValidationReport(
        sha256=hashing.hexdigest(),
        size_bytes=hashing.size,
        rows=rows,
        fraud_rows=fraud_rows,
        legitimate_rows=legitimate_rows,
        duplicate_rows=duplicate_rows,
        duplicate_groups=duplicate_groups,
        conflicting_label_groups=len(conflicting),
        conflicting_label_rows=sum(sum(counts) for counts in conflicting),
        problems=tuple(problems.messages),
        problem_count=problems.count,
    )


def validate_csv(path: Path, expected: ExpectedDataset = KAGGLE_V3) -> ValidationReport:
    """Validate the CSV file at path. See validate_stream."""
    with path.open("rb") as stream:
        return validate_stream(stream, expected)


def stream_sha256(stream: BinaryIO) -> str:
    digest = hashlib.sha256()
    while chunk := stream.read(_CHUNK_BYTES):
        digest.update(chunk)
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return stream_sha256(stream)


def verified_copy(source: Path, destination: Path, sha256: str) -> Path:
    """Copy source to destination while hashing it, and keep the copy only if its SHA-256 matches.

    Consumers of the registered asset (#20 on) call this with the sha256 from the asset's
    properties and a destination on local disk, then read only the returned copy. The checked bytes
    and the bytes read are then the same, even if the stored blob changes later. On a mismatch
    nothing is left at destination, and ChecksumMismatch is raised.
    """
    partial = destination.with_name(f".{destination.name}.partial")
    digest = hashlib.sha256()
    try:
        with source.open("rb") as reader, partial.open("wb") as writer:
            while chunk := reader.read(_CHUNK_BYTES):
                digest.update(chunk)
                writer.write(chunk)
        actual = digest.hexdigest()
        if actual != sha256.lower():
            raise ChecksumMismatch(
                f"{source.name}: SHA-256 {actual} does not match the expected {sha256}"
            )
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)
    return destination
