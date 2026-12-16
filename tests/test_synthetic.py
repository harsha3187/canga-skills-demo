import math
import statistics

import pytest

from fraud_detection.synthetic import COLUMNS, FEATURE_COLUMNS, LABEL_COLUMN, make_transactions

KAGGLE_COLUMNS = ["Time", *(f"V{i}" for i in range(1, 29)), "Amount", "Class"]


def test_rows_have_the_kaggle_columns_in_order():
    rows = make_transactions(20, fraud_count=2, seed=1)

    assert list(COLUMNS) == KAGGLE_COLUMNS
    assert all(list(row) == KAGGLE_COLUMNS for row in rows)


def test_exactly_fraud_count_rows_are_fraud():
    rows = make_transactions(200, fraud_count=7, seed=2)

    labels = [row[LABEL_COLUMN] for row in rows]
    assert len(rows) == 200
    assert set(labels) <= {0, 1}
    assert sum(labels) == 7


def test_same_seed_gives_same_rows_and_another_seed_does_not():
    first = make_transactions(50, fraud_count=5, seed=3)

    assert make_transactions(50, fraud_count=5, seed=3) == first
    assert make_transactions(50, fraud_count=5, seed=4) != first


def test_time_starts_at_zero_and_never_decreases():
    times = [row["Time"] for row in make_transactions(100, fraud_count=3, seed=5)]

    assert times[0] == 0.0
    assert times == sorted(times)


def test_values_are_finite_and_amounts_are_not_negative():
    rows = make_transactions(100, fraud_count=3, seed=6)

    for row in rows:
        assert all(isinstance(row[c], float) and math.isfinite(row[c]) for c in FEATURE_COLUMNS)
        assert row["Amount"] >= 0
        assert row["Amount"] == round(row["Amount"], 2)


def test_fraud_rows_are_shifted_from_legitimate_rows():
    rows = make_transactions(400, fraud_count=40, seed=7)

    fraud = [row["V1"] for row in rows if row[LABEL_COLUMN] == 1]
    legitimate = [row["V1"] for row in rows if row[LABEL_COLUMN] == 0]
    assert statistics.mean(fraud) > statistics.mean(legitimate) + 1


def test_zero_rows_gives_no_rows():
    assert make_transactions(0, fraud_count=0, seed=8) == []


@pytest.mark.parametrize(
    ("n_rows", "fraud_count"),
    [(-1, 0), (5, -1), (5, 6)],
)
def test_impossible_counts_are_rejected(n_rows, fraud_count):
    with pytest.raises(ValueError, match="must be"):
        make_transactions(n_rows, fraud_count=fraud_count, seed=9)
