"""Synthetic transactions shaped like the Kaggle credit card fraud dataset.

Tests and CI use these rows so the real dataset never has to be in the repository or on a CI runner.
"""

import random

FEATURE_COLUMNS: tuple[str, ...] = ("Time", *(f"V{i}" for i in range(1, 29)), "Amount")
LABEL_COLUMN = "Class"
COLUMNS: tuple[str, ...] = (*FEATURE_COLUMNS, LABEL_COLUMN)

# Fraud rows draw V1..V28 around this mean instead of 0, so a model has a signal to find.
_FRAUD_FEATURE_MEAN = 2.0


def make_transactions(n_rows: int, *, fraud_count: int, seed: int) -> list[dict[str, float | int]]:
    """Return n_rows synthetic transactions in time order with exactly fraud_count fraud rows.

    Each row has the keys in COLUMNS order. As in the real data, Time is whole seconds since the
    first row, Amount is a non-negative amount rounded to cents, and Class is 1 for fraud and 0
    otherwise. The same arguments always return the same rows.
    """
    if n_rows < 0:
        raise ValueError(f"n_rows must be 0 or more, got {n_rows}")
    if not 0 <= fraud_count <= n_rows:
        raise ValueError(f"fraud_count must be from 0 to n_rows ({n_rows}), got {fraud_count}")

    rng = random.Random(seed)
    fraud_rows = set(rng.sample(range(n_rows), fraud_count))
    rows: list[dict[str, float | int]] = []
    elapsed = 0.0
    for index in range(n_rows):
        if index:
            elapsed += rng.expovariate(0.5)
        is_fraud = index in fraud_rows
        mean = _FRAUD_FEATURE_MEAN if is_fraud else 0.0
        row: dict[str, float | int] = {"Time": float(int(elapsed))}
        for column in FEATURE_COLUMNS[1:-1]:
            row[column] = rng.gauss(mean, 1.0)
        row["Amount"] = round(rng.lognormvariate(3.0, 1.2), 2)
        row[LABEL_COLUMN] = int(is_fraud)
        rows.append(row)
    return rows
