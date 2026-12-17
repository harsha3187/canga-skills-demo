"""Check a Kaggle-format CSV in one pass, and report what it holds without echoing its values.

The checksum covers exactly the bytes that were checked. Problems name a row number and a column,
never a cell value, a header name taken from the file, or an exception's text.
"""

import csv
import hashlib
import io
import math
import os
import re
import stat
import struct
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from fraud_detection.ingestion.source import KAGGLE_V3, KAGGLE_V3_SHA256, ExpectedDataset

MAX_MESSAGES = 20
# A real row is about 500 characters. A longer record cannot be valid, and the limit keeps a file
# without line breaks, or one quoted field over many short lines, from being read into memory whole.
MAX_RECORD_CHARS = 64 * 1024
_CHUNK_BYTES = 1024 * 1024
# The dot and the digits after it form one optional group, so a run of digits can be split only one
# way. With an optional dot alone, refusing a long run of digits then `x` takes quadratic time.
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", re.ASCII)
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


class _RecordTooLong(Exception):
    pass


class _StopReading(Exception):
    pass


class _Lines:
    """Feed csv.reader one line at a time, and stop once one record passes MAX_RECORD_CHARS.

    The caller sets `record_chars` back to 0 after each record that csv.reader returns.
    """

    def __init__(self, text: io.TextIOBase) -> None:
        self._text = text
        self.record_chars = 0

    def __iter__(self) -> "_Lines":
        return self

    def __next__(self) -> str:
        line = self._text.readline(MAX_RECORD_CHARS)
        if not line:
            raise StopIteration
        self.record_chars += len(line)
        if self.record_chars > MAX_RECORD_CHARS or (
            len(line) >= MAX_RECORD_CHARS and not line.endswith(("\n", "\r"))
        ):
            raise _RecordTooLong
        return line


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
    lines = _Lines(text)
    reader = csv.reader(lines, strict=True)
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

        lines.record_chars = 0
        for row in reader:
            lines.record_chars = 0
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
    except _RecordTooLong:
        problems.add(
            f"row {rows + 1}: record longer than {MAX_RECORD_CHARS} characters; reading stopped"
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


def _open_bounded(source: Path, max_bytes: int) -> BinaryIO:
    # O_NONBLOCK keeps a FIFO swapped in for the file from blocking the open; the checks run on
    # the descriptor that is then read, so the path cannot change in between.
    descriptor = os.open(source, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_size > max_bytes:
            raise ChecksumMismatch(
                f"{source.name}: not a regular file of at most {max_bytes} bytes"
            )
        return os.fdopen(descriptor, "rb")
    except BaseException:
        os.close(descriptor)
        raise


def verified_copy(
    source: Path,
    destination: Path,
    *,
    pinned_sha256: str | None = KAGGLE_V3_SHA256,
    max_bytes: int | None = None,
) -> Path:
    """Copy source to destination while hashing it, and keep the copy only if its SHA-256 matches.

    Consumers of the registered asset (#20 on) call this with a destination on local disk, then
    read only the returned copy. The checked bytes and the bytes read are then the same, even if
    the stored blob changes later. The digest is the one pinned in code, never the asset's own
    properties: whoever creates a version sets those. With max_bytes, a source that is not a
    regular file, or that holds more bytes, is refused without filling the disk. On a refusal, or
    while no digest is pinned, nothing is left at destination and ChecksumMismatch is raised.
    """
    if pinned_sha256 is None:
        raise ChecksumMismatch(
            "no version 3 digest is pinned in KAGGLE_V3_SHA256 yet, so no copy can be verified"
        )
    # A private, uniquely named partial file, so two copies to one destination never share it.
    handle, name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".partial", dir=destination.parent
    )
    partial = Path(name)
    digest = hashlib.sha256()
    copied = 0
    try:
        with (
            os.fdopen(handle, "wb") as writer,
            source.open("rb") if max_bytes is None else _open_bounded(source, max_bytes) as reader,
        ):
            while chunk := reader.read(_CHUNK_BYTES):
                copied += len(chunk)
                if max_bytes is not None and copied > max_bytes:
                    raise ChecksumMismatch(f"{source.name}: more than {max_bytes} bytes")
                digest.update(chunk)
                writer.write(chunk)
        actual = digest.hexdigest()
        if actual != pinned_sha256.lower():
            raise ChecksumMismatch(
                f"{source.name}: SHA-256 {actual} does not match the pinned {pinned_sha256}"
            )
        os.replace(partial, destination)
    finally:
        partial.unlink(missing_ok=True)
    return destination
