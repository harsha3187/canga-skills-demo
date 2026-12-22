"""Log validation runs, finalists and the test result to MLflow, or anything with its logging API.

Each function logs into the run the caller has open: one run per seed, a parent run per finalist
approach, and one run for the winner's test result. An Azure ML job passes the `mlflow` module
itself as the tracker. Every function writes its artifacts first, then params and metrics, and
sets the `report_complete` tag last, so a run without that tag holds a partial report. That holds
only while the tracker logs synchronously, as MLflow does by default: with
`MLFLOW_ENABLE_ASYNC_LOGGING` on, a failed write can land after the tag.
"""

import json
from typing import Any, Protocol

from fraud_detection.evaluation import FALSE_ALARM_TARGET_PER_10K, Evaluation, TargetCrossing
from fraud_detection.selection import FinalistSummary, Refusals, RunResult, TestResult


class Tracker(Protocol):
    """The four MLflow functions the reports use, with MLflow's names and argument order."""

    def log_params(self, params: dict[str, Any]) -> None: ...

    def log_metrics(self, metrics: dict[str, float]) -> None: ...

    def set_tags(self, tags: dict[str, Any]) -> None: ...

    def log_dict(self, dictionary: dict[str, Any], artifact_file: str) -> None: ...


_COUNTS = (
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
)
_RATES = (
    "threshold",
    "precision",
    "recall",
    "f1",
    "accuracy",
    "average_precision",
    "roc_auc",
    "false_alarms_per_10k",
)
_INTERVALS = ("recall", "precision", "false_alarms_per_10k")
_CROSSING = (
    "threshold",
    "tied_rows",
    "tied_fraud_rows",
    "false_alarms_before",
    "false_alarms_after",
    "false_alarms_per_10k_before",
    "false_alarms_per_10k_after",
    "recall_before",
    "recall_after",
)
_SPREADS = ("recall", "false_alarms_per_10k", "average_precision", "scoring_seconds")


def evaluation_metrics(evaluation: Evaluation) -> dict[str, float]:
    """Return every metric of an evaluation as floats keyed `<partition>_<name>`."""
    prefix = evaluation.partition
    metrics = {f"{prefix}_{name}": float(getattr(evaluation, name)) for name in _COUNTS + _RATES}
    metrics[f"{prefix}_target_met"] = 1.0 if evaluation.target_met else 0.0
    for name in _INTERVALS:
        low, high = getattr(evaluation, f"{name}_interval")
        metrics[f"{prefix}_{name}_low"] = float(low)
        metrics[f"{prefix}_{name}_high"] = float(high)
    return metrics


def evaluation_report(evaluation: Evaluation) -> dict[str, Any]:
    """Return an evaluation as a JSON-ready report, grouped for reading."""
    return {
        "partition": evaluation.partition,
        "threshold": evaluation.threshold,
        "labels_sha256": evaluation.labels_sha256,
        "rows": {
            "total": evaluation.rows,
            "fraud": evaluation.fraud_rows,
            "legitimate": evaluation.legitimate_rows,
        },
        "confusion_matrix": {
            "true_positives": evaluation.true_positives,
            "false_positives": evaluation.false_positives,
            "true_negatives": evaluation.true_negatives,
            "false_negatives": evaluation.false_negatives,
        },
        "rates": {name: getattr(evaluation, name) for name in _RATES[1:]},
        "intervals": {
            "method": "wilson_95",
            **{name: list(getattr(evaluation, f"{name}_interval")) for name in _INTERVALS},
        },
        "target": {
            "max_false_alarms_per_10k": FALSE_ALARM_TARGET_PER_10K,
            "false_alarms": evaluation.false_alarms,
            "allowed_false_alarms": evaluation.allowed_false_alarms,
            "excess_false_alarms": evaluation.excess_false_alarms,
            "met": evaluation.target_met,
        },
    }


def _pr_curve(evaluation: Evaluation) -> dict[str, list[float]]:
    curve = evaluation.pr_curve
    return {
        "thresholds": curve.thresholds.tolist(),
        "precision": curve.precision.tolist(),
        "recall": curve.recall.tolist(),
    }


def _crossing(crossing: TargetCrossing | None) -> dict[str, float | int] | None:
    if crossing is None:
        return None
    return {name: getattr(crossing, name) for name in _CROSSING}


def _log_dict(tracker: Tracker, dictionary: dict[str, Any], artifact_file: str) -> None:
    # Strict JSON: refuse NaN and infinity rather than write a report other tools cannot read.
    json.dumps(dictionary, allow_nan=False)
    tracker.log_dict(dictionary, artifact_file)


def _versions(run: RunResult) -> dict[str, str]:
    return {
        "version_model": run.model_version,
        **{f"version_{key}": value for key, value in run.versions.items()},
    }


def refusals_report(refusals: Refusals) -> dict[str, Any]:
    """The rows the scoring contract refused: scored as flagged, never seen by the model."""
    return {
        "rows": refusals.rows,
        "fraud": refusals.fraud,
        "legitimate": refusals.legitimate,
        "reasons": dict(refusals.reasons),
    }


def refusals_metrics(partition: str, refusals: Refusals) -> dict[str, float]:
    """The refused row counts as floats keyed `<partition>_refused_<rows|fraud_rows|...>`."""
    return {
        f"{partition}_refused_rows": float(refusals.rows),
        f"{partition}_refused_fraud_rows": float(refusals.fraud),
        f"{partition}_refused_legitimate_rows": float(refusals.legitimate),
    }


def log_validation_run(tracker: Tracker, run: RunResult) -> None:
    """Log one seed's validation run: its params, every metric, its crossing and its curve."""
    if not isinstance(run, RunResult):
        raise TypeError("log_validation_run takes a RunResult")
    crossing = run.threshold_choice.crossing
    report = {
        "approach": run.approach,
        "seed": run.seed,
        "model_version": run.model_version,
        "score_kind": run.score_kind,
        "split": run.validation_rows.split,
        "rows_sha256": run.validation_rows.sha256,
        "scoring_seconds": run.scoring_seconds,
        **evaluation_report(run.evaluation),
        "crossing": _crossing(crossing),
        "refusals": refusals_report(run.refusals),
    }
    _log_dict(tracker, report, "validation_report.json")
    _log_dict(tracker, _pr_curve(run.evaluation), "validation_pr_curve.json")
    tracker.log_params(
        {
            "approach": run.approach,
            "seed": run.seed,
            "score_kind": run.score_kind,
            "split": run.validation_rows.split,
            **_versions(run),
            **run.params,
        }
    )
    metrics = evaluation_metrics(run.evaluation)
    metrics["validation_scoring_seconds"] = run.scoring_seconds
    metrics.update(refusals_metrics("validation", run.refusals))
    if crossing is not None:
        for name in _CROSSING:
            metrics[f"validation_crossing_{name}"] = float(getattr(crossing, name))
    tracker.log_metrics(metrics)
    tracker.set_tags(
        {"partition": "validation", "target_crossing": "no" if crossing is None else "yes"}
    )
    tracker.set_tags({"report_complete": "true"})


def log_finalist(tracker: Tracker, summary: FinalistSummary) -> None:
    """Log one approach's three seeds: the median seed, its frozen threshold and the spread."""
    if not isinstance(summary, FinalistSummary):
        raise TypeError("log_finalist takes a FinalistSummary")
    median = summary.median_run
    threshold = median.threshold_choice.threshold
    report = {
        "approach": summary.approach,
        "score_kind": median.score_kind,
        "split": median.validation_rows.split,
        "rows_sha256": median.validation_rows.sha256,
        "seeds": list(summary.seeds),
        "median_seed": median.seed,
        "frozen_threshold": threshold,
        "spreads": {
            name: {
                "min": getattr(summary, name).minimum,
                "median": getattr(summary, name).median,
                "max": getattr(summary, name).maximum,
            }
            for name in _SPREADS
        },
        "runs_best_first": [
            {
                "seed": run.seed,
                "model_version": run.model_version,
                "threshold": run.threshold_choice.threshold,
                "true_positives": run.evaluation.true_positives,
                "false_positives": run.evaluation.false_positives,
                "false_negatives": run.evaluation.false_negatives,
                "recall": run.evaluation.recall,
                "recall_interval": list(run.evaluation.recall_interval),
                "false_alarms_per_10k": run.evaluation.false_alarms_per_10k,
                "target_met": run.evaluation.target_met,
                "average_precision": run.evaluation.average_precision,
                "scoring_seconds": run.scoring_seconds,
            }
            for run in summary.runs
        ],
    }
    _log_dict(tracker, report, "finalist_summary.json")
    tracker.log_params(
        {
            "approach": summary.approach,
            "score_kind": median.score_kind,
            "split": median.validation_rows.split,
            "seeds": ",".join(str(seed) for seed in summary.seeds),
            "median_seed": median.seed,
            "version_input": median.versions["input"],
        }
    )
    metrics = {
        "finalist_frozen_threshold": threshold,
        "finalist_median_target_met": 1.0 if median.evaluation.target_met else 0.0,
    }
    for name in _SPREADS:
        spread = getattr(summary, name)
        metrics[f"finalist_{name}_min"] = spread.minimum
        metrics[f"finalist_{name}_median"] = spread.median
        metrics[f"finalist_{name}_max"] = spread.maximum
    tracker.log_metrics(metrics)
    tracker.set_tags({"report_complete": "true"})


def log_test_result(tracker: Tracker, result: TestResult) -> None:
    """Log the winner's one test evaluation at its frozen threshold, misses included."""
    if not isinstance(result, TestResult):
        raise TypeError("log_test_result takes a TestResult from evaluate_winner_on_test")
    frozen = result.frozen
    ranked = [finalist.approach for finalist in result.ranking.finalists]
    report = {
        "approach": result.approach,
        "seed": result.seed,
        "model_version": result.model_version,
        "score_kind": result.score_kind,
        "split": result.test_rows.split,
        "ranked_approaches": ranked,
        "validation_rows_sha256": frozen.validation_rows.sha256,
        "test_rows_sha256": result.test_rows.sha256,
        **evaluation_report(result.evaluation),
        "refusals": refusals_report(result.refusals),
    }
    _log_dict(tracker, report, "test_report.json")
    _log_dict(tracker, _pr_curve(result.evaluation), "test_pr_curve.json")
    tracker.log_params(
        {
            "approach": result.approach,
            "seed": result.seed,
            "score_kind": result.score_kind,
            "split": result.test_rows.split,
            "version_model": result.model_version,
            "ranked_approaches": ",".join(ranked),
        }
    )
    tracker.log_metrics(
        {
            **evaluation_metrics(result.evaluation),
            **refusals_metrics("test", result.refusals),
        }
    )
    tracker.set_tags({"partition": "test"})
    tracker.set_tags({"report_complete": "true"})
