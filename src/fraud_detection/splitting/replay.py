"""A fixed sample of held-out test rows to replay against the deployed endpoint, without labels.

Replay comes after the final evaluation, so a sample is drawn only from a `HeldOutEvaluation`:
the exact test rows that were scored. The rows depend on the split alone, so every model of that
split replays the same rows. A `ReplaySample` holds no labels, so serialising it, or sending its
`payloads()`, can never send `Class`; `replay_labels` gives them for checks offline.
"""

import hashlib
from dataclasses import dataclass

import numpy as np

from fraud_detection.splitting.partitions import HeldOutEvaluation
from fraud_detection.synthetic import FEATURE_COLUMNS


@dataclass(frozen=True)
class ReplaySample:
    """Test rows in row ID order, with the split, model and threshold they were evaluated at."""

    split_id: str
    model_version: str
    threshold: float
    row_ids: tuple[int, ...]
    features: tuple[tuple[float, ...], ...]

    def payloads(self) -> list[dict[str, float]]:
        """One fresh request body per row, keyed by `FEATURE_COLUMNS`."""
        return [dict(zip(FEATURE_COLUMNS, row, strict=True)) for row in self.features]


def _check_evaluation(evaluation: object) -> HeldOutEvaluation:
    if not isinstance(evaluation, HeldOutEvaluation):
        raise TypeError("replay needs the HeldOutEvaluation from evaluate_held_out_test")
    return evaluation


def _order(split_id: str, row_ids: np.ndarray) -> list[int]:
    """Positions of row_ids, by a SHA-256 of the split and row ID, so the order needs no seed."""
    keys = [hashlib.sha256(f"replay:{split_id}:{row_id}".encode()).digest() for row_id in row_ids]
    return sorted(range(len(keys)), key=keys.__getitem__)


def replay_sample(evaluation: HeldOutEvaluation, *, size: int) -> ReplaySample:
    """Pick size test rows: half fraud where there are enough, the rest legitimate.

    Size is from 2 to the number of test rows. At least one fraud row is taken, and fraud rows make
    up any shortfall of legitimate ones.
    """
    evaluation = _check_evaluation(evaluation)
    test = evaluation.test
    if isinstance(size, bool) or not isinstance(size, int) or not 2 <= size <= test.rows:
        raise ValueError(f"size must be an integer from 2 to {test.rows}, the test rows")
    fraud = np.flatnonzero(test.labels == 1)
    legitimate = np.flatnonzero(test.labels == 0)
    legitimate_count = min(size - min(max(1, size // 2), fraud.size), legitimate.size)
    fraud_count = size - legitimate_count
    picked = [
        int(group[position])
        for group, count in ((fraud, fraud_count), (legitimate, legitimate_count))
        for position in _order(test.split_id, test.row_ids[group])[:count]
    ]
    # Row ID order, so a row's position in the sample says nothing about its class.
    picked.sort()
    return ReplaySample(
        split_id=test.split_id,
        model_version=evaluation.result.model_version,
        threshold=evaluation.result.threshold,
        row_ids=tuple(int(test.row_ids[i]) for i in picked),
        features=tuple(tuple(float(value) for value in test.features[i]) for i in picked),
    )


def replay_labels(evaluation: HeldOutEvaluation, sample: ReplaySample) -> tuple[int, ...]:
    """The labels of the sample's rows, in its order, from the evaluation it was drawn from."""
    evaluation = _check_evaluation(evaluation)
    if not isinstance(sample, ReplaySample):
        raise TypeError("sample must be a ReplaySample")
    if (sample.split_id, sample.model_version, sample.threshold) != (
        evaluation.split_id,
        evaluation.result.model_version,
        evaluation.result.threshold,
    ):
        raise ValueError("the sample is not from this evaluation")
    test = evaluation.test
    ids = np.asarray(sample.row_ids, dtype=np.int64)
    positions = np.searchsorted(test.row_ids, ids)
    if (
        not ids.size
        or (positions >= test.rows).any()
        or not np.array_equal(test.row_ids[np.minimum(positions, test.rows - 1)], ids)
        or not np.array_equal(test.features[positions], np.asarray(sample.features))
    ):
        raise ValueError("the sample's rows are not this evaluation's test rows")
    return tuple(int(label) for label in test.labels[positions])
