"""Tests for the one-pass CSV check. Every file here is synthetic; real data never enters Git."""

import hashlib
import io
import os
import time

import pytest

from fraud_detection.ingestion import validation
from fraud_detection.ingestion.source import COLUMNS, ExpectedDataset
from fraud_detection.ingestion.validation import (
    MAX_MESSAGES,
    ChecksumMismatch,
    validate_csv,
    validate_stream,
    verified_copy,
)
from fraud_detection.synthetic import make_transactions

ROWS = 40
FRAUD = 4
EXPECTED = ExpectedDataset(rows=ROWS, fraud_rows=FRAUD, columns=COLUMNS)


@pytest.fixture
def rows():
    return make_transactions(ROWS, fraud_count=FRAUD, seed=7)


def check(data, expected=EXPECTED):
    return validate_stream(io.BytesIO(data), expected)


def replace_cell(data, row_number, column, value):
    lines = data.decode().split("\n")
    cells = lines[row_number].split(",")
    cells[COLUMNS.index(column)] = value
    lines[row_number] = ",".join(cells)
    return "\n".join(lines).encode()


def test_a_valid_file_passes_and_its_checksum_covers_every_byte(tmp_path, rows, kaggle_csv):
    data = kaggle_csv(rows)
    path = tmp_path / "creditcard.csv"
    path.write_bytes(data)

    report = validate_csv(path, EXPECTED)

    assert report.passed
    assert report.problems == ()
    assert (report.rows, report.fraud_rows, report.legitimate_rows) == (ROWS, FRAUD, ROWS - FRAUD)
    assert report.sha256 == hashlib.sha256(data).hexdigest()
    assert report.size_bytes == len(data)
    assert check(data) == report


def test_windows_line_endings_pass(rows, kaggle_csv):
    assert check(kaggle_csv(rows, newline="\r\n")).passed


def test_duplicates_and_conflicting_labels_are_counted_but_kept(rows, kaggle_csv):
    legit = next(row for row in rows if row["Class"] == 0)
    fraud = next(row for row in rows if row["Class"] == 1)
    flipped = {**legit, "Class": 1}
    negative_zero = {**fraud, "V1": -0.0}
    positive_zero = {**fraud, "V1": 0.0}
    body = [row for row in rows if row is not legit and row is not fraud]
    body = [*body[: ROWS - 6], legit, legit, legit, flipped, negative_zero, positive_zero]
    expected = ExpectedDataset(
        rows=ROWS, fraud_rows=sum(row["Class"] for row in body), columns=COLUMNS
    )

    report = check(kaggle_csv(body), expected)

    assert report.passed
    assert report.rows == ROWS
    assert report.duplicate_rows == 3
    assert report.duplicate_groups == 2
    assert report.conflicting_label_groups == 1
    assert report.conflicting_label_rows == 4


@pytest.mark.parametrize(
    ("columns", "detail"),
    [
        (COLUMNS[:-1], "missing Class"),
        ((COLUMNS[1], COLUMNS[0], *COLUMNS[2:]), "out of order"),
        ((*COLUMNS, "Extra"), "1 unexpected"),
    ],
)
def test_a_wrong_header_fails(rows, kaggle_csv, columns, detail):
    header = ",".join(f'"{name}"' for name in columns)
    body = kaggle_csv(rows).split(b"\n", 1)[1]

    report = check(header.encode() + b"\n" + body)

    assert not report.passed
    assert report.problems[0].startswith("header: ")
    assert detail in report.problems[0]


def test_an_empty_file_fails():
    report = check(b"")

    assert report.problems == ("header: file is empty",)
    assert report.sha256 == hashlib.sha256(b"").hexdigest()


def test_wrong_row_and_fraud_counts_fail(rows, kaggle_csv):
    expected = ExpectedDataset(rows=ROWS + 1, fraud_rows=FRAUD + 1, columns=COLUMNS)

    report = check(kaggle_csv(rows), expected)

    assert report.problems == (
        f"rows: expected {ROWS + 1}, found {ROWS}",
        f"fraud rows: expected {FRAUD + 1}, found {FRAUD}",
    )


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("", "missing value"),
        ("  ", "missing value"),
        ("nan", "non-finite value"),
        ("-inf", "non-finite value"),
        ("Infinity", "non-finite value"),
        ("1e999", "non-finite value"),
        ("12abc", "not a number"),
        (".", "not a number"),
        ("e5", "not a number"),
        ("1e", "not a number"),
        ("1e+", "not a number"),
        ("+", "not a number"),
        ("1.2.3", "not a number"),
        ("0x1A", "not a number"),
        ("inf", "non-finite value"),
        ("\u0663", "not a number"),
        ("\uff11", "not a number"),
        ("1_0", "not a number"),
        ('"1.0\n"', "not a number"),
    ],
)
def test_a_bad_feature_cell_fails_without_echoing_the_value(rows, kaggle_csv, value, message):
    data = replace_cell(kaggle_csv(rows), 3, "V5", value)

    report = check(data)

    assert report.problems == (f"row 3, column V5: {message}",)
    if value.strip():
        assert all(value not in problem for problem in report.problems)


@pytest.mark.parametrize(
    "value",
    [
        "0",
        "42",
        "-7",
        "+3",
        "1.",
        "1.5",
        ".5",
        "-.5",
        "+0.25",
        "1e5",
        "1E-5",
        "2.5e+10",
        "-.5e3",
        "7.E2",
    ],
)
def test_plain_decimal_numbers_pass(rows, kaggle_csv, value):
    report = check(replace_cell(kaggle_csv(rows), 3, "V5", value))

    assert report.problems == ()


@pytest.mark.parametrize(
    "value",
    ["1" * 60_000 + "x", "1" * 30_000 + "." + "1" * 30_000 + "x", "-" + "1" * 60_000 + ".e5x"],
)
def test_a_long_cell_that_is_not_a_number_is_refused_in_linear_time(rows, kaggle_csv, value):
    data = replace_cell(kaggle_csv(rows), 3, "V5", value)

    start = time.perf_counter()
    report = check(data)
    elapsed = time.perf_counter() - start

    assert report.problems == ("row 3, column V5: not a number",)
    # The quadratic pattern took about a minute here; the linear one takes a few milliseconds.
    assert elapsed < 1.0


@pytest.mark.parametrize("value", ['"2"', '"0.5"', "-1"])
def test_a_label_other_than_0_or_1_fails(rows, kaggle_csv, value):
    report = check(replace_cell(kaggle_csv(rows), 5, "Class", value))

    assert "row 5, column Class: label is not 0 or 1" in report.problems


def test_a_short_row_fails(rows, kaggle_csv):
    lines = kaggle_csv(rows).split(b"\n")
    lines[2] = lines[2].rsplit(b",", 1)[0]

    report = check(b"\n".join(lines))

    assert f"row 2: expected {len(COLUMNS)} fields, found {len(COLUMNS) - 1}" in report.problems


def test_an_unterminated_quote_in_the_last_row_fails(rows, kaggle_csv):
    data = kaggle_csv(rows).rstrip(b"\n")
    data = data[: data.rindex(b'"')]

    report = check(data)

    assert not report.passed
    assert report.problems[-1] == f"row {ROWS}: invalid CSV structure; reading stopped"


def test_problems_are_capped_but_all_are_counted(rows, kaggle_csv):
    data = kaggle_csv(rows)
    for row_number in range(1, 31):
        data = replace_cell(data, row_number, "Amount", "x")

    report = check(data)

    assert len(report.problems) == MAX_MESSAGES
    assert report.problem_count == 30


def test_reading_stops_once_there_are_more_rows_than_expected(rows, kaggle_csv):
    expected = ExpectedDataset(rows=5, fraud_rows=1, columns=COLUMNS)
    data = kaggle_csv(rows)

    report = check(data, expected)

    assert report.problems == ("rows: more than the expected 5; reading stopped",)
    assert report.rows == 6
    assert report.sha256 == hashlib.sha256(data).hexdigest()


def test_a_line_without_breaks_stops_reading(monkeypatch, rows, kaggle_csv):
    monkeypatch.setattr(validation, "MAX_RECORD_CHARS", 1024)
    data = kaggle_csv(rows) + b"1" * 5000

    report = check(data)

    assert (
        report.problems[-1]
        == f"row {ROWS + 1}: record longer than 1024 characters; reading stopped"
    )
    assert report.size_bytes == len(data)


def test_a_quoted_field_over_many_short_lines_stops_reading(monkeypatch, rows, kaggle_csv):
    monkeypatch.setattr(validation, "MAX_RECORD_CHARS", 1024)
    data = kaggle_csv(rows[:1]) + b'"' + b"1\n" * 600 + b'"\n'

    report = check(data)

    assert report.problems[-1] == "row 2: record longer than 1024 characters; reading stopped"
    assert report.size_bytes == len(data)


def test_bytes_that_are_not_utf8_fail(rows, kaggle_csv):
    data = replace_cell(kaggle_csv(rows), 2, "V3", "1.0").replace(b"1.0", b"1.\xff", 1)

    report = check(data)

    assert not report.passed
    assert report.problems[-1].endswith("bytes are not valid UTF-8; reading stopped")
    assert report.sha256 == hashlib.sha256(data).hexdigest()


def test_verified_copy_keeps_a_matching_copy(tmp_path):
    source = tmp_path / "mounted.csv"
    source.write_bytes(b"synthetic bytes")
    destination = tmp_path / "local" / "creditcard.csv"
    destination.parent.mkdir()

    result = verified_copy(
        source,
        destination,
        pinned_sha256=hashlib.sha256(b"synthetic bytes").hexdigest().upper(),
    )

    assert result == destination
    assert destination.read_bytes() == b"synthetic bytes"
    assert sorted(path.name for path in destination.parent.iterdir()) == ["creditcard.csv"]


def test_verified_copy_leaves_nothing_on_a_mismatch(tmp_path):
    source = tmp_path / "mounted.csv"
    source.write_bytes(b"changed in storage")
    destination = tmp_path / "local" / "creditcard.csv"
    destination.parent.mkdir()

    with pytest.raises(ChecksumMismatch, match="does not match the pinned"):
        verified_copy(source, destination, pinned_sha256=hashlib.sha256(b"registered").hexdigest())

    assert list(destination.parent.iterdir()) == []


def test_verified_copy_refuses_while_no_digest_is_pinned(tmp_path):
    source = tmp_path / "mounted.csv"
    source.write_bytes(b"synthetic bytes")
    destination = tmp_path / "local" / "creditcard.csv"
    destination.parent.mkdir()

    with pytest.raises(ChecksumMismatch, match="no version 3 digest is pinned"):
        verified_copy(source, destination, pinned_sha256=None)

    assert list(destination.parent.iterdir()) == []


@pytest.mark.parametrize("swap", ["one byte too many", "a FIFO", "a folder"])
def test_verified_copy_with_a_size_cap_refuses_more_bytes_or_a_source_that_is_not_a_file(
    tmp_path, swap
):
    data = b"synthetic bytes"
    pinned = hashlib.sha256(data).hexdigest()
    source = tmp_path / "mounted.csv"
    source.write_bytes(data)
    destination = tmp_path / "local" / "creditcard.csv"
    destination.parent.mkdir()
    assert verified_copy(source, destination, pinned_sha256=pinned, max_bytes=len(data))
    destination.unlink()
    if swap == "a FIFO":
        source.unlink()
        os.mkfifo(source)
    elif swap == "a folder":
        source.unlink()
        source.mkdir()
    cap = len(data) - 1 if swap == "one byte too many" else len(data)

    with pytest.raises(ChecksumMismatch, match=f"not a regular file of at most {cap} bytes"):
        verified_copy(source, destination, pinned_sha256=pinned, max_bytes=cap)

    assert list(destination.parent.iterdir()) == []


class _ReaderThatLetsAnotherCopyRun(io.BytesIO):
    def __init__(self, data, other_copy):
        super().__init__(data)
        self._other_copy = other_copy

    def read(self, size=-1):
        chunk = super().read(size)
        if not chunk and self._other_copy is not None:
            other_copy, self._other_copy = self._other_copy, None
            other_copy()
        return chunk


class _SourceThatLetsAnotherCopyRun:
    """Starts a second verified_copy to the same destination just as this one finishes reading."""

    name = "mounted.csv"

    def __init__(self, data, other_copy):
        self._data = data
        self._other_copy = other_copy

    def open(self, mode):
        return _ReaderThatLetsAnotherCopyRun(self._data, self._other_copy)


def test_verified_copy_is_not_disturbed_by_another_copy_to_the_same_destination(tmp_path):
    registered = b"registered bytes"
    pinned = hashlib.sha256(registered).hexdigest()
    changed = tmp_path / "changed.csv"
    changed.write_bytes(b"changed in storage")
    destination = tmp_path / "local" / "creditcard.csv"
    destination.parent.mkdir()

    def other_copy():
        with pytest.raises(ChecksumMismatch):
            verified_copy(changed, destination, pinned_sha256=pinned)

    source = _SourceThatLetsAnotherCopyRun(registered, other_copy)
    result = verified_copy(source, destination, pinned_sha256=pinned)

    assert result.read_bytes() == registered
    assert list(destination.parent.iterdir()) == [destination]
