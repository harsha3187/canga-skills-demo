import json
import math
import re

import numpy as np
import pytest

from fraud_detection.evaluation import LARGEST_SCORE
from fraud_detection.reporting import log_finalist, log_test_result, log_validation_run
from fraud_detection.selection import (
    PartitionRows,
    Scorer,
    evaluate_winner_on_test,
    rank_finalists,
    score_validation,
    summarize_finalist,
)

ROWS = 2_000
FRAUD = 20
LABELS = np.array([1] * FRAUD + [0] * (ROWS - FRAUD))
FEATURES = np.zeros((ROWS, 2))
VALIDATION = PartitionRows(
    partition="validation", split="split-1", row_ids=np.arange(ROWS), labels=LABELS
)
TEST = PartitionRows(
    partition="test", split="split-1", row_ids=np.arange(ROWS, 2 * ROWS), labels=LABELS
)
METRIC_NAMES = [
    "rows",
    "fraud_rows",
    "legitimate_rows",
    "true_positives",
    "false_positives",
    "true_negatives",
    "false_negatives",
    "false_alarms",
    "allowed_false_alarms",
    "excess_false_alarms",
    "threshold",
    "precision",
    "recall",
    "f1",
    "accuracy",
    "average_precision",
    "roc_auc",
    "false_alarms_per_10k",
    "target_met",
    "recall_low",
    "recall_high",
    "precision_low",
    "precision_high",
    "false_alarms_per_10k_low",
    "false_alarms_per_10k_high",
]


class StrictTracker:
    """Records what is logged; refuses what MLflow refuses and anything after the report ends."""

    KEY = re.compile(r"[/\w.\- :]{1,250}")

    def __init__(self):
        self.params, self.metrics, self.tags, self.artifacts, self.calls = {}, {}, {}, {}, []

    def _record(self, call, keys):
        assert self.tags.get("report_complete") != "true", f"{call} after report_complete"
        for key in keys:
            assert self.KEY.fullmatch(key), f"MLflow refuses the key {key!r}"
        self.calls.append(call)

    def log_params(self, params):
        self._record("log_params", params)
        for key, value in params.items():
            assert key not in self.params, f"param {key!r} logged twice"
            assert isinstance(value, str | int | float), f"param {key!r} is {value!r}"
            self.params[key] = str(value)

    def log_metrics(self, metrics):
        self._record("log_metrics", metrics)
        for key, value in metrics.items():
            assert type(value) is float, f"metric {key!r} is {value!r}"
            assert math.isfinite(value), f"metric {key!r} is {value!r}"
            self.metrics[key] = value

    def set_tags(self, tags):
        self._record("set_tags", tags)
        assert all(isinstance(value, str) for value in tags.values())
        self.tags.update(tags)

    def log_dict(self, dictionary, artifact_file):
        self._record("log_dict", [])
        assert re.fullmatch(r"[a-z_]+\.json", artifact_file)
        assert artifact_file not in self.artifacts
        self.artifacts[artifact_file] = json.loads(json.dumps(dictionary, allow_nan=False))


def validation_scores(caught, threshold=10.0):
    """Two legitimate rows above `caught` fraud at `threshold`, then a tied group of one legitimate
    and three fraud rows at 8.0 that takes false alarms from 2 (10 per 10,000) to 3 (15). Any
    `threshold` between 8.0 and 10.5 keeps the rows in the same order, so only the threshold moves.
    """
    scores = np.zeros(ROWS)
    scores[:caught] = threshold
    scores[caught : caught + 3] = 8.0
    scores[caught + 3 : FRAUD] = -1.0
    scores[FRAUD : FRAUD + 2] = 10.5
    scores[FRAUD + 2] = 8.0
    return scores


def make_run(approach, seed, caught=None, threshold=10.0, scores=None):
    if scores is None:
        scores = validation_scores(caught, threshold)
    ticks = iter(range(100))
    return score_validation(
        approach=approach,
        seed=seed,
        scorer=Scorer(f"{approach}-seed-{seed}", "logit", lambda _features: scores),
        features=FEATURES,
        feature_row_ids=VALIDATION.row_ids,
        rows=VALIDATION,
        params={"hidden_units": 64, "learning_rate": 0.001},
        versions={"input": "manifest-1", "code": "abc123"},
        clock=lambda: (seed + 1) * next(ticks),
    )


def make_mlp(seeds, thresholds):
    """The mlp's seeds, best first, catch 16, 15 and 14 fraud at their own thresholds."""
    return summarize_finalist(
        make_run("mlp", seed, caught, threshold=threshold)
        for seed, caught, threshold in zip(seeds, (16, 15, 14), thresholds, strict=True)
    )


@pytest.fixture(scope="module")
def mlp():
    # The median seed's threshold (10.25) is neither the best seed's nor the cnn's 10.0, so logging
    # or testing at either shows up.
    return make_mlp(seeds=(1, 0, 2), thresholds=(9.0, 10.25, 9.5))


@pytest.fixture(scope="module")
def ranking(mlp):
    cnn = summarize_finalist(make_run("cnn", seed, 10) for seed in (0, 1, 2))
    return rank_finalists([cnn, mlp])


def test_a_seed_run_logs_every_agreed_metric_its_crossing_params_and_artifacts(mlp):
    run = mlp.median_run
    tracker = StrictTracker()

    log_validation_run(tracker, run)

    assert tracker.calls == [
        "log_dict",
        "log_dict",
        "log_params",
        "log_metrics",
        "set_tags",
        "set_tags",
    ]
    assert tracker.params == {
        "approach": "mlp",
        "seed": "0",
        "score_kind": "logit",
        "split": "split-1",
        "version_model": "mlp-seed-0",
        "version_input": "manifest-1",
        "version_code": "abc123",
        "hidden_units": "64",
        "learning_rate": "0.001",
    }
    expected = {
        "validation_rows": 2_000,
        "validation_fraud_rows": 20,
        "validation_legitimate_rows": 1_980,
        "validation_true_positives": 15,
        "validation_false_positives": 2,
        "validation_true_negatives": 1_978,
        "validation_false_negatives": 5,
        "validation_false_alarms": 2,
        "validation_allowed_false_alarms": 2,
        "validation_excess_false_alarms": 0,
        "validation_threshold": 10.25,
        "validation_precision": 15 / 17,
        "validation_recall": 0.75,
        "validation_f1": 30 / 37,
        "validation_accuracy": 0.9965,
        "validation_average_precision": 0.791336,
        "validation_roc_auc": 0.899053,
        "validation_false_alarms_per_10k": 10.0,
        "validation_target_met": 1.0,
        "validation_recall_low": 0.531299,
        "validation_recall_high": 0.888138,
        "validation_precision_low": 0.656636,
        "validation_precision_high": 0.967120,
        "validation_false_alarms_per_10k_low": 2.7428,
        "validation_false_alarms_per_10k_high": 36.3893,
        "validation_scoring_seconds": 1.0,
        "validation_crossing_threshold": 8.0,
        "validation_crossing_tied_rows": 4,
        "validation_crossing_tied_fraud_rows": 3,
        "validation_crossing_false_alarms_before": 2,
        "validation_crossing_false_alarms_after": 3,
        "validation_crossing_false_alarms_per_10k_before": 10.0,
        "validation_crossing_false_alarms_per_10k_after": 15.0,
        "validation_crossing_recall_before": 0.75,
        "validation_crossing_recall_after": 0.9,
        "validation_refused_rows": 0,
        "validation_refused_fraud_rows": 0,
        "validation_refused_legitimate_rows": 0,
    }
    assert tracker.metrics == pytest.approx(expected, abs=1e-4)
    assert {f"validation_{name}" for name in METRIC_NAMES} <= set(tracker.metrics)
    assert tracker.tags == {
        "partition": "validation",
        "target_crossing": "yes",
        "report_complete": "true",
    }
    report = tracker.artifacts["validation_report.json"]
    assert report["rows_sha256"] == VALIDATION.sha256
    assert report["labels_sha256"] == VALIDATION.labels_sha256
    assert report["confusion_matrix"] == {
        "true_positives": 15,
        "false_positives": 2,
        "true_negatives": 1_978,
        "false_negatives": 5,
    }
    assert report["target"] == {
        "max_false_alarms_per_10k": 10,
        "false_alarms": 2,
        "allowed_false_alarms": 2,
        "excess_false_alarms": 0,
        "met": True,
    }
    assert report["crossing"] == {
        "threshold": 8.0,
        "tied_rows": 4,
        "tied_fraud_rows": 3,
        "false_alarms_before": 2,
        "false_alarms_after": 3,
        "false_alarms_per_10k_before": 10.0,
        "false_alarms_per_10k_after": 15.0,
        "recall_before": 0.75,
        "recall_after": 0.9,
    }
    assert report["refusals"] == {"rows": 0, "fraud": 0, "legitimate": 0, "reasons": {}}
    curve = tracker.artifacts["validation_pr_curve.json"]
    assert curve["thresholds"] == [10.5, 10.25, 8.0, 0.0, -1.0]
    assert curve["recall"] == [0.0, 0.75, 0.9, 0.9, 1.0]
    assert curve["precision"] == pytest.approx([0.0, 15 / 17, 18 / 21, 18 / 1_998, 0.01])


def test_a_run_that_meets_the_target_at_every_threshold_logs_no_crossing():
    labels = np.array([1] * 999 + [0])
    rows = PartitionRows(
        partition="validation", split="split-1", row_ids=range(1_000), labels=labels
    )
    scores = np.linspace(1.0, 0.0, 1_000)
    run = score_validation(
        approach="mlp",
        seed=0,
        scorer=Scorer("mlp-seed-0", "logit", lambda _features: scores),
        features=np.zeros((1_000, 2)),
        feature_row_ids=rows.row_ids,
        rows=rows,
        params={},
        versions={"input": "manifest-1"},
    )
    tracker = StrictTracker()

    log_validation_run(tracker, run)

    assert tracker.tags["target_crossing"] == "no"
    assert not any(key.startswith("validation_crossing_") for key in tracker.metrics)
    assert tracker.artifacts["validation_report.json"]["crossing"] is None


@pytest.mark.parametrize(
    ("seeds", "thresholds", "median_seed", "frozen"),
    [
        # Best, median and worst seed, and the threshold each picks. The median seed's threshold is
        # the highest, then the lowest, so logging the highest, the lowest or the middle one fails a
        # case. The median seed changes too, so logging seed 0's threshold fails as well.
        ((1, 0, 2), (9.0, 10.25, 9.5), 0, 10.25),
        ((0, 1, 2), (10.25, 9.0, 9.5), 1, 9.0),
    ],
    ids=["median-seed-highest", "median-seed-lowest"],
)
def test_a_finalist_logs_its_median_seed_frozen_threshold_and_spread_over_seeds(
    seeds, thresholds, median_seed, frozen
):
    tracker = StrictTracker()

    log_finalist(tracker, make_mlp(seeds, thresholds))

    assert tracker.calls == ["log_dict", "log_params", "log_metrics", "set_tags"]
    assert tracker.params == {
        "approach": "mlp",
        "score_kind": "logit",
        "split": "split-1",
        "seeds": "0,1,2",
        "median_seed": str(median_seed),
        "version_input": "manifest-1",
    }
    assert tracker.metrics == pytest.approx(
        {
            "finalist_frozen_threshold": frozen,
            "finalist_median_target_met": 1.0,
            "finalist_recall_min": 0.7,
            "finalist_recall_median": 0.75,
            "finalist_recall_max": 0.8,
            "finalist_false_alarms_per_10k_min": 10.0,
            "finalist_false_alarms_per_10k_median": 10.0,
            "finalist_false_alarms_per_10k_max": 10.0,
            "finalist_average_precision_min": 0.7415,
            "finalist_average_precision_median": 0.791336,
            "finalist_average_precision_max": 0.841157,
            "finalist_scoring_seconds_min": 1.0,
            "finalist_scoring_seconds_median": 2.0,
            "finalist_scoring_seconds_max": 3.0,
        },
        abs=1e-6,
    )
    assert tracker.tags == {"report_complete": "true"}
    summary = tracker.artifacts["finalist_summary.json"]
    assert (summary["median_seed"], summary["frozen_threshold"]) == (median_seed, frozen)
    assert summary["rows_sha256"] == VALIDATION.sha256
    best = summary["runs_best_first"]
    assert [run["seed"] for run in best] == list(seeds)
    assert [run["threshold"] for run in best] == list(thresholds)
    assert [run["true_positives"] for run in best] == [16, 15, 14]
    assert [run["false_negatives"] for run in best] == [4, 5, 6]
    assert [run["model_version"] for run in best] == [f"mlp-seed-{seed}" for seed in seeds]
    assert best[0]["recall_interval"] == pytest.approx([0.583983, 0.919342], abs=1e-6)
    # make_run's clock gives seed s a scoring time of s + 1 seconds.
    assert [run["scoring_seconds"] for run in best] == [seed + 1.0 for seed in seeds]
    assert [run["target_met"] for run in best] == [True, True, True]


def test_a_finalist_whose_median_seed_missed_the_target_logs_the_miss():
    # Seeds 1 and 2 flag every fraud row but 3 legitimate ones, where 2,000 rows allow 2, so they
    # rank below seed 0 despite their recall, and seed 1, the faster, is the median.
    overflowing = np.zeros(ROWS)
    overflowing[: FRAUD + 3] = LARGEST_SCORE
    finalist = summarize_finalist(
        [
            make_run("ae", 0, 15),
            make_run("ae", 1, scores=overflowing),
            make_run("ae", 2, scores=overflowing),
        ]
    )
    tracker = StrictTracker()

    log_finalist(tracker, finalist)

    assert tracker.metrics["finalist_median_target_met"] == 0.0
    best = tracker.artifacts["finalist_summary.json"]["runs_best_first"]
    assert [(run["seed"], run["recall"], run["target_met"]) for run in best] == [
        (0, 0.75, True),
        (1, 1.0, False),
        (2, 1.0, False),
    ]


def test_the_test_result_logs_the_target_miss_at_the_frozen_threshold(ranking):
    # The frozen threshold lets 3 false alarms through 2,000 test rows, where 2 are allowed.
    # The cnn's threshold (10.0) would catch 14 fraud, the worst seed's (9.5) 16 and the best's 18.
    scores = np.zeros(ROWS)
    scores[:12] = 10.25
    scores[12:14] = 10.0
    scores[14:16] = 9.5
    scores[16:18] = 9.0
    scores[FRAUD : FRAUD + 3] = 11.0
    # Two flagged rows, one of each class, were refused by the scoring contract, so they score
    # LARGEST_SCORE (#129).
    reasons = [None] * ROWS
    reasons[0], reasons[FRAUD] = "Amount is too large", "V3 is too far out"
    scores[[0, FRAUD]] = LARGEST_SCORE
    result = evaluate_winner_on_test(
        ranking,
        scorer=Scorer("mlp-seed-0", "logit", lambda _features: scores, lambda _: reasons),
        features=FEATURES,
        feature_row_ids=TEST.row_ids,
        rows=TEST,
    )
    tracker = StrictTracker()

    log_test_result(tracker, result)

    assert tracker.calls == [
        "log_dict",
        "log_dict",
        "log_params",
        "log_metrics",
        "set_tags",
        "set_tags",
    ]
    assert tracker.params == {
        "approach": "mlp",
        "seed": "0",
        "score_kind": "logit",
        "split": "split-1",
        "version_model": "mlp-seed-0",
        "ranked_approaches": "mlp,cnn",
    }
    refused = ("test_refused_rows", "test_refused_fraud_rows", "test_refused_legitimate_rows")
    assert set(tracker.metrics) == {f"test_{name}" for name in METRIC_NAMES} | set(refused)
    assert [tracker.metrics[name] for name in refused] == [2.0, 1.0, 1.0]
    missed = {name: tracker.metrics[f"test_{name}"] for name in METRIC_NAMES}
    assert missed["target_met"] == 0.0
    assert (missed["threshold"], missed["false_alarms_per_10k"]) == (10.25, 15.0)
    assert (missed["false_alarms"], missed["allowed_false_alarms"]) == (3.0, 2.0)
    assert (missed["excess_false_alarms"], missed["false_negatives"]) == (1.0, 8.0)
    assert (missed["recall_low"], missed["recall_high"]) == pytest.approx(
        (0.386582, 0.781193), abs=1e-6
    )
    assert (missed["false_alarms_per_10k_low"], missed["false_alarms_per_10k_high"]) == (
        pytest.approx((5.1026, 44.0103), abs=1e-4)
    )
    assert tracker.tags == {"partition": "test", "report_complete": "true"}
    report = tracker.artifacts["test_report.json"]
    assert report["ranked_approaches"] == ["mlp", "cnn"]
    assert (report["validation_rows_sha256"], report["test_rows_sha256"]) == (
        VALIDATION.sha256,
        TEST.sha256,
    )
    assert report["target"]["met"] is False
    assert report["refusals"] == {
        "rows": 2,
        "fraud": 1,
        "legitimate": 1,
        "reasons": {"Amount is too large": 1, "V3 is too far out": 1},
    }
    assert tracker.artifacts["test_pr_curve.json"]["thresholds"] == [
        LARGEST_SCORE,
        11.0,
        10.25,
        10.0,
        9.5,
        9.0,
        0.0,
    ]


def test_each_report_takes_only_the_record_it_describes(mlp):
    tracker = StrictTracker()

    with pytest.raises(TypeError, match="takes a RunResult"):
        log_validation_run(tracker, mlp)
    with pytest.raises(TypeError, match="takes a FinalistSummary"):
        log_finalist(tracker, mlp.median_run)
    with pytest.raises(TypeError, match="takes a TestResult"):
        log_test_result(tracker, mlp.median_run.evaluation)
    assert tracker.calls == []
