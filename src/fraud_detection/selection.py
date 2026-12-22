"""Rank seed runs on validation, pick each approach's median seed, and score the winner on test.

Everything here except `evaluate_winner_on_test` works on the validation partition only (Decision
#10). The workflow describes each partition with a `PartitionRows` record from the frozen split
manifest and loads each checkpoint as a `Scorer`, so every result says which rows and which model
it came from.
"""

import hashlib
import math
import numbers
import re
import statistics
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import InitVar, dataclass, field
from types import MappingProxyType

import numpy as np
from numpy.typing import ArrayLike

from fraud_detection.evaluation import (
    LARGEST_SCORE,
    PARTITIONS,
    Evaluation,
    Partition,
    ThresholdChoice,
    choose_review_threshold,
    evaluate,
)
from fraud_detection.metrics import labels_sha256

# The same seed range as training.TrainingConfig, kept here so this module needs no torch.
MAX_SEED = 2**32 - 1
RESERVED_PARAMS = frozenset(
    {"approach", "seed", "score_kind", "split", "ranked_approaches", "seeds", "median_seed"}
)

ParamValue = str | int | float | bool

_NAME = re.compile(r"[A-Za-z0-9_.-]{1,100}")
# MLflow 3 silently truncates a param value longer than this, so longer values are refused.
MAX_PARAM_LENGTH = 6_000
_INT64_MAX = np.iinfo(np.int64).max
# Only evaluate_winner_on_test holds this, so only it issues a TestResult.
_ISSUE = object()


def _check_name(what: str, value: object) -> None:
    if not isinstance(value, str) or not _NAME.fullmatch(value) or value in {".", ".."}:
        raise ValueError(
            f"{what} must be 1 to 100 characters from A-Z a-z 0-9 _ . -, got {value!r}"
        )


def _check_text(what: str, value: object) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{what} must be a non-empty string, got {value!r}")
    if len(value) > MAX_PARAM_LENGTH:
        raise ValueError(f"{what} must be at most {MAX_PARAM_LENGTH} characters")


def _read_only(values: np.ndarray) -> np.ndarray:
    values = values.copy()
    values.setflags(write=False)
    return values


@dataclass(frozen=True, eq=False)
class PartitionRows:
    """The rows of one partition, from the frozen split manifest, in the order they are scored.

    Row IDs are the transactions' integer IDs; labels are 1 for fraud and 0 otherwise. Both are
    stored as read-only copies. `sha256` covers the IDs and labels, so two records are equal only
    when they hold the same rows with the same labels in the same order.
    """

    partition: Partition
    split: str
    row_ids: np.ndarray
    labels: np.ndarray
    labels_sha256: str = field(init=False)
    sha256: str = field(init=False)

    def __post_init__(self) -> None:
        if self.partition not in PARTITIONS:
            raise ValueError(f"partition must be one of {PARTITIONS}, got {self.partition!r}")
        _check_text("split", self.split)
        ids = np.asarray(self.row_ids)
        if ids.ndim != 1 or ids.size == 0:
            raise ValueError(f"row_ids must be a non-empty 1-D array, got shape {ids.shape}")
        if ids.dtype.kind not in "iu":
            raise TypeError(f"row_ids must be integers, got dtype {ids.dtype}")
        if ids.dtype.kind == "u" and ids.max() > _INT64_MAX:
            raise ValueError("row_ids must fit in a signed 64-bit integer")
        ids = ids.astype(np.int64)
        if np.unique(ids).size != ids.size:
            raise ValueError("row_ids must be unique")
        y = np.asarray(self.labels)
        if y.shape != ids.shape:
            raise ValueError(f"need one label per row ID, got {y.shape} labels for {ids.size} IDs")
        if not np.isin(y, (0, 1)).all():
            raise ValueError("labels must be 0 or 1")
        if y.all() or not y.any():
            raise ValueError("a partition needs at least one fraud row and one legitimate row")
        y = y.astype(np.uint8)
        digest = hashlib.sha256(ids.astype("<i8").tobytes())
        digest.update(y.tobytes())
        object.__setattr__(self, "row_ids", _read_only(ids))
        object.__setattr__(self, "labels", _read_only(y))
        object.__setattr__(self, "labels_sha256", labels_sha256(y))
        object.__setattr__(self, "sha256", digest.hexdigest())

    @property
    def rows(self) -> int:
        return int(self.row_ids.size)

    def _identity(self) -> tuple[str, str, str]:
        return (self.partition, self.split, self.sha256)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PartitionRows):
            return NotImplemented
        return self._identity() == other._identity()

    def __hash__(self) -> int:
        return hash(self._identity())


@dataclass(frozen=True)
class Scorer:
    """A loaded checkpoint's scoring function, bound to that checkpoint and its kind of score.

    `score` maps a feature matrix to one finite score per row, higher meaning more likely fraud,
    for example `logit` for the classifiers or `reconstruction_error` for the autoencoder.
    `refused`, when given, maps the same matrix to one entry per row: the reason the scoring
    contract refuses that row, or None. A refused row is never given to the model; `score` must
    give it exactly `LARGEST_SCORE`, so it is flagged for review at any threshold (D-124) and ranks
    above every scored row, whatever the scorer. It still counts in the threshold and the metrics
    as a flagged row: a refused legitimate row is a false alarm. For example, a scorer that gives a
    refused row 2.0 is refused even when 2.0 is above the threshold, since 2.0 could rank it below
    a scored row.
    """

    model_version: str
    score_kind: str
    score: Callable[[np.ndarray], ArrayLike]
    refused: Callable[[np.ndarray], Iterable[str | None]] | None = None

    def __post_init__(self) -> None:
        _check_text("model_version", self.model_version)
        _check_name("score_kind", self.score_kind)
        if not callable(self.score):
            raise TypeError("score must be callable")
        if self.refused is not None and not callable(self.refused):
            raise TypeError("refused must be callable")


def _is_count_of(value: object, minimum: int) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value >= minimum


@dataclass(frozen=True)
class Refusals:
    """The rows of a partition that the scoring contract refused, in all, by class and by reason.

    A refused row scores the largest score, so the evaluation counts it as flagged; these counts
    say how many of the flagged rows the model never scored (D-124). `reasons` maps each refusal
    reason to its number of rows, sorted by reason, and is stored read-only.
    """

    rows: int = 0
    fraud: int = 0
    legitimate: int = 0
    reasons: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("rows", "fraud", "legitimate"):
            if not _is_count_of(getattr(self, name), 0):
                raise ValueError(f"refused {name} must be an integer of 0 or more")
        if self.fraud + self.legitimate != self.rows:
            raise ValueError("refused fraud and legitimate rows must add up to the refused rows")
        reasons = self.reasons
        if (
            not isinstance(reasons, Mapping)
            or not all(isinstance(r, str) and r and _is_count_of(n, 1) for r, n in reasons.items())
            or sum(reasons.values()) != self.rows
        ):
            raise ValueError(
                "reasons must give each refusal reason its number of rows, adding up to the rows"
            )
        object.__setattr__(self, "reasons", MappingProxyType(dict(sorted(reasons.items()))))


def _refusals(
    scorer: Scorer, features: np.ndarray, labels: np.ndarray
) -> tuple[Refusals, np.ndarray]:
    """The scorer's refusals of these rows, and which rows they are. Calls `refused` once."""
    if scorer.refused is None:
        return Refusals(), np.zeros(labels.shape, dtype=bool)
    reasons = list(scorer.refused(features))
    if len(reasons) != labels.size or not all(
        reason is None or (isinstance(reason, str) and reason) for reason in reasons
    ):
        raise ValueError("the scorer must give one refusal reason or None per row")
    refused = np.array([reason is not None for reason in reasons], dtype=bool)
    rows, fraud = int(refused.sum()), int(labels[refused].sum())
    counts = Counter(reason for reason in reasons if reason is not None)
    return Refusals(rows, fraud, rows - fraud, counts), refused


def _check_refused_scored_largest(scores: np.ndarray, refused: np.ndarray) -> None:
    """Refuse the scores before they choose a threshold or give a metric (#129)."""
    if (scores[refused] != LARGEST_SCORE).any():
        raise ValueError(
            "a refused row must score LARGEST_SCORE, so it is flagged at any threshold and ranks "
            "above every scored row"
        )


def _check_refusals(refusals: object, evaluation: Evaluation) -> None:
    if not isinstance(refusals, Refusals):
        raise TypeError("refusals must be a Refusals")
    if refusals.fraud > evaluation.true_positives or (
        refusals.legitimate > evaluation.false_positives
    ):
        raise ValueError("every refused row must be counted as flagged in the evaluation")


def _check_seed(seed: object) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= MAX_SEED:
        raise ValueError(f"seed must be an integer from 0 to {MAX_SEED}, got {seed!r}")


def _checked_params(params: Mapping[str, ParamValue]) -> Mapping[str, ParamValue]:
    params = dict(params)
    for key, value in params.items():
        _check_name("a param name", key)
        if key in RESERVED_PARAMS or key.startswith("version_"):
            raise ValueError(f"param name {key!r} is reserved for the report")
        if not isinstance(value, str | int | float):
            raise TypeError(f"param {key!r} must be a string, number or bool, got {value!r}")
        if len(str(value)) > MAX_PARAM_LENGTH:
            raise ValueError(f"param {key!r} must be at most {MAX_PARAM_LENGTH} characters")
    return MappingProxyType(params)


def _checked_versions(versions: Mapping[str, str]) -> Mapping[str, str]:
    versions = dict(versions)
    for key, value in versions.items():
        _check_name("a version name", key)
        _check_text(f"version {key!r}", value)
    if "input" not in versions:
        raise ValueError("versions must include the input data version under 'input'")
    if "model" in versions:
        raise ValueError("the model version comes from the scorer, not from versions")
    return MappingProxyType(versions)


@dataclass(frozen=True)
class RunResult:
    """One seed's checkpoint scored on the validation partition, at its own review threshold.

    `refusals` counts the validation rows the scoring contract refused, all flagged (D-124).
    """

    approach: str
    seed: int
    model_version: str
    score_kind: str
    validation_rows: PartitionRows
    threshold_choice: ThresholdChoice
    evaluation: Evaluation
    scoring_seconds: float
    params: Mapping[str, ParamValue]
    versions: Mapping[str, str]
    refusals: Refusals

    def __post_init__(self) -> None:
        _check_name("approach", self.approach)
        _check_seed(self.seed)
        _check_text("model_version", self.model_version)
        _check_name("score_kind", self.score_kind)
        rows = self.validation_rows
        if not isinstance(rows, PartitionRows) or rows.partition != "validation":
            raise ValueError("a run's rows record must be of the validation partition")
        if not isinstance(self.evaluation, Evaluation) or self.evaluation.partition != "validation":
            raise ValueError("a run's evaluation must be of the validation partition")
        if not isinstance(self.threshold_choice, ThresholdChoice):
            raise TypeError("threshold_choice must be a ThresholdChoice")
        if self.evaluation.threshold != self.threshold_choice.threshold:
            raise ValueError("the evaluation must be at the chosen threshold")
        labels_hashes = {self.threshold_choice.labels_sha256, self.evaluation.labels_sha256}
        if labels_hashes != {rows.labels_sha256}:
            raise ValueError("the threshold and evaluation must use the rows record's labels")
        _check_refusals(self.refusals, self.evaluation)
        seconds = self.scoring_seconds
        if isinstance(seconds, bool) or not isinstance(seconds, numbers.Real):
            raise TypeError(f"scoring_seconds must be a number, got {seconds!r}")
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError(f"scoring_seconds must be finite and not negative, got {seconds}")
        object.__setattr__(self, "scoring_seconds", float(seconds))
        object.__setattr__(self, "params", _checked_params(self.params))
        object.__setattr__(self, "versions", _checked_versions(self.versions))


def _check_feature_rows(
    features: ArrayLike, feature_row_ids: ArrayLike, rows: PartitionRows
) -> np.ndarray:
    """Check the features are the record's rows in order, and return them as an array."""
    ids = np.asarray(feature_row_ids)
    if ids.dtype.kind not in "iu" or not np.array_equal(ids, rows.row_ids):
        raise ValueError("the feature rows must be the rows record's rows, in the same order")
    features = np.asarray(features)
    if features.ndim == 0 or len(features) != rows.rows:
        raise ValueError(
            f"need one feature row per row ID, got shape {features.shape} for {rows.rows} rows"
        )
    return features


def _scores(scorer: Scorer, features: np.ndarray, rows: int) -> np.ndarray:
    # A copy, so a scorer that reuses its output buffer cannot change these scores later.
    scores = np.array(scorer.score(features), dtype=np.float64)
    if scores.shape != (rows,):
        raise ValueError(f"the scorer must return one score per row, got shape {scores.shape}")
    if not np.isfinite(scores).all():
        raise ValueError("the scorer returned a score that is not finite")
    return scores


def score_validation(
    *,
    approach: str,
    seed: int,
    scorer: Scorer,
    features: ArrayLike,
    feature_row_ids: ArrayLike,
    rows: PartitionRows,
    params: Mapping[str, ParamValue],
    versions: Mapping[str, str],
    clock: Callable[[], float] = time.perf_counter,
    timing_repeats: int = 3,
) -> RunResult:
    """Score one seed's checkpoint on validation, choose its threshold and evaluate it there.

    The first call warms the scorer up and gives the scores. The scoring time is the median of
    `timing_repeats` more calls, each over the whole validation set. The scorer's refusals are
    counted once, and every refused row must score `LARGEST_SCORE` before a threshold is chosen.
    """
    if not isinstance(rows, PartitionRows) or rows.partition != "validation":
        raise ValueError("score_validation scores the validation partition only")
    if not isinstance(scorer, Scorer):
        raise TypeError("scorer must be a Scorer")
    features = _check_feature_rows(features, feature_row_ids, rows)
    if (
        isinstance(timing_repeats, bool)
        or not isinstance(timing_repeats, int)
        or timing_repeats < 1
    ):
        raise ValueError(f"timing_repeats must be a positive integer, got {timing_repeats!r}")

    scores = _scores(scorer, features, rows.rows)
    refusals, refused = _refusals(scorer, features, rows.labels)
    _check_refused_scored_largest(scores, refused)
    durations = []
    for _ in range(timing_repeats):
        start = clock()
        scorer.score(features)
        durations.append(clock() - start)
    choice = choose_review_threshold(rows.labels, scores)
    return RunResult(
        approach=approach,
        seed=seed,
        model_version=scorer.model_version,
        score_kind=scorer.score_kind,
        validation_rows=rows,
        threshold_choice=choice,
        evaluation=evaluate(rows.labels, scores, choice.threshold, partition="validation"),
        scoring_seconds=statistics.median(durations),
        params=params,
        versions=versions,
        refusals=refusals,
    )


def ranking_key(run: RunResult) -> tuple[bool, int, int, float, float, str, int]:
    """Validation target met first, then the Decision #10 order.

    Every run that meets the target ranks ahead of every run that misses it (#48; the target is
    Decision #4's). Within each group: more fraud caught, then fewer false alarms, higher AP, less
    scoring time, name and seed. For example, a run catching 20 of 20 fraud at 15 false alarms per
    10,000 ranks below one catching 19 at none. When every run misses, the order is the Decision #10
    order.
    """
    evaluation = run.evaluation
    return (
        not evaluation.target_met,
        -evaluation.true_positives,
        evaluation.false_positives,
        -evaluation.average_precision,
        run.scoring_seconds,
        run.approach,
        run.seed,
    )


def _one_validation_record(records: Iterable[PartitionRows]) -> None:
    if len(set(records)) > 1:
        raise ValueError("all runs must be scored on the same validation rows")


def rank_runs(runs: Iterable[RunResult]) -> tuple[RunResult, ...]:
    """Return the runs best first. Every run must share the validation rows and be unique."""
    runs = tuple(runs)
    if not all(isinstance(run, RunResult) for run in runs):
        raise TypeError("rank_runs takes RunResult values")
    _one_validation_record(run.validation_rows for run in runs)
    identities = [(run.approach, run.seed) for run in runs]
    if len(set(identities)) != len(identities):
        raise ValueError("two runs share an approach and seed; replace a rerun instead")
    return tuple(sorted(runs, key=ranking_key))


@dataclass(frozen=True)
class Spread:
    minimum: float
    median: float
    maximum: float

    @classmethod
    def of(cls, values: Iterable[float]) -> "Spread":
        values = sorted(values)
        return cls(minimum=values[0], median=statistics.median(values), maximum=values[-1])


@dataclass(frozen=True)
class FinalistSummary:
    """One approach's three seed runs, best first; the middle one is its median run.

    The order is `ranking_key`'s, so a seed that misses the validation target is the median run
    only when two of the three seeds miss it.
    """

    runs: tuple[RunResult, RunResult, RunResult]

    def __post_init__(self) -> None:
        runs = tuple(self.runs)
        if len(runs) != 3:
            raise ValueError(f"a finalist needs exactly three seed runs, got {len(runs)}")
        if rank_runs(runs) != runs:
            raise ValueError("a finalist's runs must be in ranking order")
        first = runs[0]
        for run in runs[1:]:
            if (run.approach, run.score_kind) != (first.approach, first.score_kind):
                raise ValueError("a finalist's runs must share one approach and score kind")
            if dict(run.params) != dict(first.params):
                raise ValueError("a finalist's runs must share their params; only the seed differs")
            if run.versions["input"] != first.versions["input"]:
                raise ValueError("a finalist's runs must share the input data version")
            if run.versions.get("code") != first.versions.get("code"):
                raise ValueError("a finalist's runs must share the code version")
        object.__setattr__(self, "runs", runs)

    @property
    def approach(self) -> str:
        return self.runs[0].approach

    @property
    def seeds(self) -> tuple[int, ...]:
        return tuple(sorted(run.seed for run in self.runs))

    @property
    def median_run(self) -> RunResult:
        return self.runs[1]

    @property
    def recall(self) -> Spread:
        return Spread.of(run.evaluation.recall for run in self.runs)

    @property
    def false_alarms_per_10k(self) -> Spread:
        return Spread.of(run.evaluation.false_alarms_per_10k for run in self.runs)

    @property
    def average_precision(self) -> Spread:
        return Spread.of(run.evaluation.average_precision for run in self.runs)

    @property
    def scoring_seconds(self) -> Spread:
        return Spread.of(run.scoring_seconds for run in self.runs)


def summarize_finalist(runs: Iterable[RunResult]) -> FinalistSummary:
    """Return one approach's three seed runs as a finalist, best first."""
    return FinalistSummary(runs=rank_runs(runs))


@dataclass(frozen=True)
class FinalistRanking:
    """The finalists ranked by their median runs; the first is the winner."""

    finalists: tuple[FinalistSummary, ...]

    def __post_init__(self) -> None:
        finalists = tuple(self.finalists)
        if not finalists:
            raise ValueError("a ranking needs at least one finalist")
        if not all(isinstance(finalist, FinalistSummary) for finalist in finalists):
            raise TypeError("a ranking takes FinalistSummary values")
        approaches = [finalist.approach for finalist in finalists]
        if len(set(approaches)) != len(approaches):
            raise ValueError("each approach can be a finalist only once")
        _one_validation_record(finalist.median_run.validation_rows for finalist in finalists)
        if len({finalist.seeds for finalist in finalists}) != 1:
            raise ValueError("all finalists must use the same seeds")
        if len({finalist.median_run.versions.get("code") for finalist in finalists}) != 1:
            raise ValueError("all finalists must come from the same code version")
        keys = [ranking_key(finalist.median_run) for finalist in finalists]
        if keys != sorted(keys):
            raise ValueError("finalists must be in ranking order of their median runs")
        object.__setattr__(self, "finalists", finalists)

    @property
    def winner(self) -> FinalistSummary:
        return self.finalists[0]

    @property
    def target_met(self) -> bool:
        """Whether the winner's median run met the validation target.

        False means no finalist's median run met it: the winner is the best of the misses, by the
        Decision #10 order, and the miss must be reported (#48).
        """
        return self.winner.median_run.evaluation.target_met


def rank_finalists(summaries: Iterable[FinalistSummary]) -> FinalistRanking:
    """Return the finalists ranked by their median runs."""
    summaries = tuple(summaries)
    if not all(isinstance(summary, FinalistSummary) for summary in summaries):
        raise TypeError("rank_finalists takes FinalistSummary values")
    return FinalistRanking(tuple(sorted(summaries, key=lambda s: ranking_key(s.median_run))))


def _check_test_request(
    ranking: FinalistRanking, model_version: str, score_kind: str, rows: PartitionRows
) -> RunResult:
    """Check everything about a test request that needs no scores, and return the frozen run."""
    if not isinstance(ranking, FinalistRanking):
        raise TypeError("the test step takes a FinalistRanking")
    frozen = ranking.winner.median_run
    if (model_version, score_kind) != (frozen.model_version, frozen.score_kind):
        raise ValueError(
            f"only the winner's median checkpoint {frozen.model_version!r} ({frozen.score_kind}) "
            f"may be scored on test, got {model_version!r} ({score_kind})"
        )
    if not isinstance(rows, PartitionRows) or rows.partition != "test":
        raise ValueError("the test step scores the test partition only")
    validation = frozen.validation_rows
    if rows.split != validation.split:
        raise ValueError(f"the test rows must come from split {validation.split!r}")
    if np.isin(rows.row_ids, validation.row_ids).any():
        raise ValueError("the test rows share a row ID with the validation rows")
    return frozen


@dataclass(frozen=True)
class TestResult:
    """The winner's median checkpoint scored once on the locked test rows at its frozen threshold.

    Only `evaluate_winner_on_test` issues one. Its own checks refuse a changed threshold,
    partition, labels or checkpoint name, but cannot tell which scorer produced the evaluation;
    that is why nothing else may issue one.
    """

    __test__ = False  # Not a pytest test class.

    ranking: FinalistRanking
    model_version: str
    score_kind: str
    test_rows: PartitionRows
    evaluation: Evaluation
    refusals: Refusals
    # Not stored, so dataclasses.replace cannot carry it over to an altered copy.
    _issued_by: InitVar[object] = None

    def __post_init__(self, _issued_by: object) -> None:
        if _issued_by is not _ISSUE:
            raise ValueError("a TestResult is issued only by evaluate_winner_on_test")
        frozen = _check_test_request(
            self.ranking, self.model_version, self.score_kind, self.test_rows
        )
        evaluation = self.evaluation
        if not isinstance(evaluation, Evaluation) or evaluation.partition != "test":
            raise ValueError("a TestResult's evaluation must be of the test partition")
        if evaluation.threshold != frozen.threshold_choice.threshold:
            raise ValueError("the test evaluation must be at the winner's frozen threshold")
        if evaluation.labels_sha256 != self.test_rows.labels_sha256:
            raise ValueError("the test evaluation must use the test rows record's labels")
        _check_refusals(self.refusals, evaluation)

    @property
    def frozen(self) -> RunResult:
        return self.ranking.winner.median_run

    @property
    def approach(self) -> str:
        return self.frozen.approach

    @property
    def seed(self) -> int:
        return self.frozen.seed

    @property
    def threshold(self) -> float:
        return self.frozen.threshold_choice.threshold


def evaluate_winner_on_test(
    ranking: FinalistRanking,
    *,
    scorer: Scorer,
    features: ArrayLike,
    feature_row_ids: ArrayLike,
    rows: PartitionRows,
) -> TestResult:
    """Score the winner's median checkpoint once on the locked test rows at its frozen threshold.

    Every check runs before the scorer is called, so a refused request never scores test rows.
    The threshold is never retuned here; a target miss is reported, not fixed. The scorer's
    refusals are counted once, and every refused row must score `LARGEST_SCORE` before the
    metrics are computed.
    """
    if not isinstance(scorer, Scorer):
        raise TypeError("scorer must be a Scorer")
    frozen = _check_test_request(ranking, scorer.model_version, scorer.score_kind, rows)
    features = _check_feature_rows(features, feature_row_ids, rows)
    scores = _scores(scorer, features, rows.rows)
    refusals, refused = _refusals(scorer, features, rows.labels)
    _check_refused_scored_largest(scores, refused)
    threshold = frozen.threshold_choice.threshold
    return TestResult(
        ranking=ranking,
        model_version=scorer.model_version,
        score_kind=scorer.score_kind,
        test_rows=rows,
        evaluation=evaluate(rows.labels, scores, threshold, partition="test"),
        refusals=refusals,
        _issued_by=_ISSUE,
    )
