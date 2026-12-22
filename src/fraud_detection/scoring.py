"""The payment scoring contract of Decision #12, and the replay that checks a deployed endpoint.

A request is one JSON payment: a nonempty `transaction_id` and the 30 raw columns, `Time`, `V1` to
`V28` and `Amount`, as numbers. Anything else is refused, `Class` included. So is a payment with an
`Amount` or a V outside the train range its transform holds (D-123), or, behind that, a feature
more than 1000 train standard deviations from the train mean (D-45). The answer is the same
transaction ID, the model version, the model's risk score and a review flag, set when the score is
at or above the frozen threshold. Nothing here authorizes a payment; a flag only asks for review.

`handle_request` answers 200 with the score, 400 with a reason that never quotes the request, or 500
when the model fails. Any answer other than 200 means the payment was not scored, and the caller
sends it to review. Offline, `score_raw` gives a row the contract refuses the largest score, so it
is flagged as the endpoint's caller would review it, and `refused_rows` says which rows and why, so
the reports count them apart (D-124).

After the final evaluation, `evaluate_with_reference` records the score of every test row, and
`replay_plan` picks 100 of them, both classes and the 20 closest to the threshold. #28 sends them
to the endpoint, and `compare_replay` checks each answer: the same ID, version and flag, a score
within `REPLAY_TOLERANCE`, and a flag that is its own score >= the threshold.

This module needs only NumPy and the standard library, so an endpoint can import it before torch.
"""

import json
import logging
import math
import numbers
from collections.abc import Callable, Sequence
from dataclasses import InitVar, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from fraud_detection.evaluation import LARGEST_SCORE
from fraud_detection.features import (
    AMOUNT_MARGIN,
    RAW_COLUMNS,
    V_MARGIN,
    FeatureTransform,
    _digest,
    raw_features,
)
from fraud_detection.selection import FinalistRanking, Scorer, _check_name, _check_text
from fraud_detection.splitting.partitions import (
    HeldOutEvaluation,
    SplitManifest,
    _check_manifest,
    _is_count,
    _is_hex64,
    evaluate_held_out_test,
)
from fraud_detection.splitting.replay import _order

MAX_BODY_BYTES = 16_384
MAX_ANSWER_BYTES = 65_536
MAX_PLAN_BYTES = 4_194_304
# A backstop behind the train range (D-123): a row inside it may still be refused here (D-45).
# Train rows can't be more than about 412 standard deviations out, and real rows reach about 102.
MAX_STANDARDIZED = 1_000.0
REPLAY_SIZE = 100
REPLAY_NEAR = 20
REPLAY_TOLERANCE = 1e-5
REPLAY_FORMAT = "fraud-replay-plan/1"
PLAN_NAME = "replay_plan.json"
PAYMENT_FIELDS: tuple[str, ...] = ("transaction_id", *RAW_COLUMNS)
RESPONSE_FIELDS: tuple[str, ...] = ("transaction_id", "model_version", "score", "review_flag")
NOT_SCORED = "the payment was not scored"

_NOT_BELOW_ZERO = ("Time", "Amount")
_PLAN_KEYS = {"format", "split_id", "model_version", "threshold", "fraud_cases", "cases"}
_CASE_KEYS = {"transaction_id", "row_id", "near_threshold", "body", "expected"}
_EXPECTED_KEYS = {"score", "review_flag"}
_LOG = logging.getLogger(__name__)
# Only this module holds it, so only evaluate_with_reference issues ReferenceScores.
_ISSUE = object()


class PaymentRefused(ValueError):
    """The payment can't be scored. The message never quotes it, so it is safe to send back."""


class ReplayRefused(ValueError):
    """A replay can't be built, read or trusted."""


class IncompleteBody(Exception):
    """A request body that didn't arrive whole, so there is no payment to score (#69).

    `handle_request` answers it with the fixed 500. Its message is the reason the body is
    incomplete, never a byte of the body.
    """


class _Unreadable(ValueError):
    pass


class _Repeated(ValueError):
    pass


class _BelowZero(float):
    """A number written with a minus sign and a nonzero digit, such as -1e-400, which is -0.0."""


def _number(text: str) -> float:
    # float() turns text too large for a float into inf, which the field check then refuses.
    value = float(text)
    mantissa = text.lower().partition("e")[0]
    if text.startswith("-") and any(digit in mantissa for digit in "123456789"):
        return _BelowZero(value)
    return value


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise _Repeated
    return result


def _text(body: object, limit: int, what: str) -> str:
    too_large = f"{what} is larger than {limit} bytes"
    if isinstance(body, bytes | bytearray):
        if len(body) > limit:
            raise _Unreadable(too_large)
        try:
            return bytes(body).decode("utf-8")
        except UnicodeDecodeError:
            raise _Unreadable(f"{what} is not UTF-8") from None
    if isinstance(body, str):
        if len(body) > limit:
            raise _Unreadable(too_large)
        try:
            size = len(body.encode("utf-8"))
        except UnicodeEncodeError:
            raise _Unreadable(f"{what} is not UTF-8") from None
        if size > limit:
            raise _Unreadable(too_large)
        return body
    raise _Unreadable(f"{what} must be text")


def _loads(
    body: object,
    limit: int,
    what: str,
    *,
    parse_float: Callable[[str], Any],
    parse_int: Callable[[str], Any],
) -> Any:
    """Strict JSON: at most limit bytes of UTF-8, no repeated key, and a refusal never quotes it.

    NaN and Infinity become floats, so the check of the field they are in refuses them by name.
    """
    text = _text(body, limit, what)
    try:
        return json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_constant=float,
            parse_float=parse_float,
            parse_int=parse_int,
        )
    except _Repeated:
        raise _Unreadable(f"{what} repeats a key") from None
    except RecursionError:
        raise _Unreadable(f"{what} is nested too deeply") from None
    except ValueError:
        raise _Unreadable(f"{what} is not valid JSON") from None


def _finite(what: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{what} must be a number")
    try:
        result = float(value)
    except OverflowError:
        result = math.inf
    if not math.isfinite(result):
        raise ValueError(f"{what} must be finite")
    return result


@dataclass(frozen=True)
class Payment:
    """A payment that passed the contract: its transaction ID and the 30 raw values, in order."""

    transaction_id: str
    values: tuple[float, ...]

    def fields(self) -> dict[str, float]:
        return dict(zip(RAW_COLUMNS, self.values, strict=True))


def parse_payment(body: str | bytes) -> Payment:
    """Read one payment, refusing anything Decision #12 doesn't allow, with `PaymentRefused`.

    The body is one JSON object of at most `MAX_BODY_BYTES` of UTF-8, with exactly
    `PAYMENT_FIELDS`. Every number is read from its text: integers become floats, NaN, Infinity
    and numbers too large for a float are refused, and `Time` and `Amount` are refused when written
    below 0, even when the float rounds to -0.0, as -1e-400 does. `-0` and `-0.0` pass.
    """
    try:
        data = _loads(body, MAX_BODY_BYTES, "the body", parse_float=_number, parse_int=_number)
    except _Unreadable as error:
        raise PaymentRefused(str(error)) from None
    if not isinstance(data, dict):
        raise PaymentRefused("the body must be a JSON object")
    if "Class" in data:
        raise PaymentRefused("Class is not accepted")
    unknown = len(set(data) - set(PAYMENT_FIELDS))
    if unknown:
        raise PaymentRefused(
            f"{unknown} unknown field{'s are' if unknown > 1 else ' is'} not accepted"
        )
    missing = [name for name in PAYMENT_FIELDS if name not in data]
    if missing:
        raise PaymentRefused(
            f"missing field{'s' if len(missing) > 1 else ''}: {', '.join(missing)}"
        )
    transaction_id = data["transaction_id"]
    if not isinstance(transaction_id, str) or not transaction_id:
        raise PaymentRefused("transaction_id must be a nonempty string")
    values = []
    for column in RAW_COLUMNS:
        value = data[column]
        if not isinstance(value, float):
            raise PaymentRefused(f"{column} must be a number")
        if not math.isfinite(value):
            raise PaymentRefused(f"{column} must be a finite number")
        if column in _NOT_BELOW_ZERO and isinstance(value, _BelowZero):
            raise PaymentRefused(f"{column} must be 0 or more")
        values.append(float(value))
    return Payment(transaction_id=transaction_id, values=tuple(values))


@dataclass(frozen=True)
class ScoreResponse:
    """The answer to one payment. `review_flag` asks for review; it never authorizes a payment."""

    transaction_id: str
    model_version: str
    score: float
    review_flag: bool

    def __post_init__(self) -> None:
        if not isinstance(self.transaction_id, str) or not self.transaction_id:
            raise ValueError("transaction_id must be a nonempty string")
        _check_text("model_version", self.model_version)
        object.__setattr__(self, "score", _finite("score", self.score))
        if not isinstance(self.review_flag, bool):
            raise TypeError("review_flag must be a bool")

    def to_json(self) -> str:
        """Exactly the four `RESPONSE_FIELDS`, in that order, as ASCII JSON."""
        answer = {name: getattr(self, name) for name in RESPONSE_FIELDS}
        return json.dumps(answer, allow_nan=False)


@dataclass(frozen=True, eq=False)
class ScoringModel:
    """One checkpoint as the endpoint serves it: its version, preprocessing and frozen threshold.

    `score_features` maps standardized features, one row per payment in `transform.features`
    order, to one score per row, higher meaning more likely fraud. The test evaluation scores
    through `scorer()` and the endpoint through `score_payment`, so both run the same code.
    """

    model_version: str
    score_kind: str
    threshold: float
    transform: FeatureTransform
    score_features: Callable[[np.ndarray], ArrayLike]

    def __post_init__(self) -> None:
        _check_text("model_version", self.model_version)
        _check_name("score_kind", self.score_kind)
        object.__setattr__(self, "threshold", _finite("threshold", self.threshold))
        if not isinstance(self.transform, FeatureTransform):
            raise TypeError("transform must be a FeatureTransform")
        if not callable(self.score_features):
            raise TypeError("score_features must be callable")

    def _score_features(self, features: np.ndarray) -> np.ndarray:
        rows = len(features)
        try:
            scores = np.array(self.score_features(features), dtype=np.float64)
        except PaymentRefused:
            # Only the contract refuses a payment with a reason; from the model it's a failure.
            raise RuntimeError("the model failed") from None
        if scores.shape != (rows,):
            raise ValueError(f"the model must return one score per row, got shape {scores.shape}")
        # Fail closed: a score that isn't a number is flagged for review.
        return np.nan_to_num(scores, nan=LARGEST_SCORE, posinf=LARGEST_SCORE, neginf=LARGEST_SCORE)

    def score_raw(self, raw: ArrayLike) -> np.ndarray:
        """Scores of raw rows in `RAW_COLUMNS` order, as the test evaluation takes them.

        A row the contract refuses, as `refused_rows` says, is never given to the model and
        scores `LARGEST_SCORE`, so it is flagged for review at any threshold (D-124). The other
        rows go to the model together. Each gets the score `score_payment` gives it alone, up to
        the float rounding a batched model call can change; `replay_plan` checks that (D-46).
        """
        reasons, kept, features = screen_rows(self.transform, raw)
        scores = np.full(len(reasons), LARGEST_SCORE)
        if len(kept):
            scores[kept] = self._score_features(features)
        return scores

    def refused_rows(self, raw: ArrayLike) -> tuple[str | None, ...]:
        """Per raw row, the reason `score_payment` would refuse it alone, or None."""
        return tuple(screen_rows(self.transform, raw)[0])

    def scorer(self) -> Scorer:
        return Scorer(self.model_version, self.score_kind, self.score_raw, self.refused_rows)

    def score_payment(self, body: str | bytes) -> ScoreResponse:
        """Score one JSON payment, or refuse it with `PaymentRefused`."""
        payment = parse_payment(body)
        raw = _as_refusal(lambda: raw_features([payment.fields()]))
        (reason,), _, features = screen_rows(self.transform, raw)
        if reason is not None:
            raise PaymentRefused(reason)
        score = float(self._score_features(features)[0])
        return ScoreResponse(
            transaction_id=payment.transaction_id,
            model_version=self.model_version,
            score=score,
            review_flag=score >= self.threshold,
        )


def _as_refusal(call: Callable[[], np.ndarray]) -> np.ndarray:
    try:
        return call()
    except ValueError as error:
        raise PaymentRefused(str(error)) from None


def screen_rows(
    transform: FeatureTransform, raw: ArrayLike
) -> tuple[list[str | None], np.ndarray, np.ndarray]:
    """Each raw row's refusal reason or None, then the positions and features of the rows to score.

    A row is refused when a value is outside the train range (D-123), else when a standardized
    feature is more than `MAX_STANDARDIZED` from the train mean (D-45). A table that isn't raw
    rows, or features too large for float32, refuse the whole call with `PaymentRefused`. Serving,
    `score_validation`, the test step and the training loop's validation pass all screen rows with
    this, so a row refused in one is refused in all (#128). For example, a row with `Amount` 1e300
    is refused here under every feature set and never transformed.
    """
    outside = _as_refusal(lambda: transform.outside_train_range(raw))
    reasons: list[str | None] = [_range_reason(int(column)) for column in outside]
    kept = np.flatnonzero(outside < 0)
    if not len(kept):
        return reasons, kept, np.empty((0, transform.n_features))
    features = _as_refusal(lambda: transform.apply(np.asarray(raw)[kept]))
    beyond = np.abs(features) > MAX_STANDARDIZED
    far = beyond.any(axis=1)
    for position, row in zip(kept[far].tolist(), beyond[far], strict=True):
        reasons[position] = (
            f"{transform.features[int(np.argmax(row))]} is more than 1000 train standard "
            "deviations from the train mean"
        )
    return reasons, kept[~far], features[~far]


def _range_reason(column: int) -> str | None:
    """Why a raw row is outside the train range, from `outside_train_range`'s column for it."""
    if column < 0:
        return None
    name = RAW_COLUMNS[column]
    if name == "Amount":
        return f"Amount is more than {AMOUNT_MARGIN:g} times the largest train Amount"
    return f"{name} is more than {V_MARGIN:g} times its largest train distance from the train mean"


def handle_request(model: ScoringModel, body: object) -> tuple[int, str]:
    """Answer one request with an HTTP status and JSON text.

    200 holds the `ScoreResponse`, 400 the reason the payment was refused, and 500 says only that
    the payment was not scored; the error's own text isn't sent or logged, as it may quote values.
    A body the server didn't receive whole comes as an `IncompleteBody` and gets the 500 unscored.
    """
    if not isinstance(model, ScoringModel):
        raise TypeError("handle_request needs a ScoringModel")
    try:
        if isinstance(body, IncompleteBody):
            raise body
        answer = model.score_payment(body)
    except PaymentRefused as error:
        return 400, json.dumps({"error": str(error)})
    except Exception as error:
        _LOG.error("a payment was not scored: %s", type(error).__name__)
        return 500, json.dumps({"error": NOT_SCORED})
    return 200, answer.to_json()


@dataclass(frozen=True, eq=False)
class ReferenceScores:
    """The score of every test row, recorded during the one held-out evaluation.

    Only `evaluate_with_reference` issues them, so they are the scores that evaluation used.
    `refused` marks the test rows the contract refused, which scored `LARGEST_SCORE` unseen by
    the model; replay never picks them, as the endpoint answers them 400, not a score (D-124).
    """

    evaluation: HeldOutEvaluation
    model: ScoringModel
    scores: np.ndarray
    refused: np.ndarray
    # Not stored, so dataclasses.replace cannot carry it over to an altered copy.
    _issued_by: InitVar[object] = None

    def __post_init__(self, _issued_by: object) -> None:
        if _issued_by is not _ISSUE:
            raise ValueError("ReferenceScores are issued only by evaluate_with_reference")
        if not isinstance(self.evaluation, HeldOutEvaluation):
            raise TypeError("evaluation must be a HeldOutEvaluation")
        if not isinstance(self.model, ScoringModel):
            raise TypeError("model must be a ScoringModel")
        scores = np.array(self.scores, dtype=np.float64)
        if scores.shape != (self.evaluation.test.rows,):
            raise ValueError("need one recorded score per test row")
        refused = np.asarray(self.refused)
        if refused.dtype != np.bool_ or refused.shape != scores.shape:
            raise ValueError("need one recorded refusal flag per test row")
        if int(refused.sum()) != self.evaluation.result.refusals.rows:
            raise ValueError("the refused rows must be the ones the evaluation counted")
        if (scores[refused] != LARGEST_SCORE).any():
            raise ValueError("a refused row must have the largest score")
        # Backed by immutable bytes, so the recorded scores can't be made writable and edited.
        object.__setattr__(self, "scores", np.frombuffer(scores.tobytes(), np.float64))
        object.__setattr__(self, "refused", np.frombuffer(refused.tobytes(), np.bool_))


def evaluate_with_reference(
    manifest: SplitManifest, test_folder: Path, *, ranking: FinalistRanking, model: ScoringModel
) -> ReferenceScores:
    """Run `evaluate_held_out_test` with model, and record the score it gave each test row.

    The model must hold the winner's frozen threshold and a transform fitted on this split. Both
    are checked before `test.csv` is read, and the test rows are scored once. The rows the model
    refuses are recorded as well, from one call of `refused_rows`.
    """
    manifest = _check_manifest(manifest)
    if not isinstance(ranking, FinalistRanking):
        raise TypeError("the test step takes a FinalistRanking")
    if not isinstance(model, ScoringModel):
        raise TypeError("model must be a ScoringModel")
    if model.threshold != ranking.winner.median_run.threshold_choice.threshold:
        raise ReplayRefused("the model's threshold is not the winner's frozen threshold")
    if model.transform.split_id != manifest.split_id:
        raise ReplayRefused("the model's feature transform was not fitted on this split")
    recorded: list[np.ndarray] = []
    refusals: list[tuple[str | None, ...]] = []

    def score(raw: np.ndarray) -> np.ndarray:
        if recorded:
            raise ReplayRefused("the test rows are scored only once")
        scores = model.score_raw(raw)
        recorded.append(scores.copy())
        return scores

    def refused(raw: np.ndarray) -> tuple[str | None, ...]:
        if refusals:
            raise ReplayRefused("the test rows' refusals are read only once")
        refusals.append(model.refused_rows(raw))
        return refusals[0]

    scorer = Scorer(model.model_version, model.score_kind, score, refused)
    evaluation = evaluate_held_out_test(manifest, test_folder, ranking=ranking, scorer=scorer)
    if len(recorded) != 1 or len(refusals) != 1:
        raise ReplayRefused("the test rows must be scored exactly once")
    mask = np.array([reason is not None for reason in refusals[0]], dtype=bool)
    return ReferenceScores(evaluation, model, recorded[0], mask, _issued_by=_ISSUE)


@dataclass(frozen=True)
class ReplayCase:
    """One payment to send, the test row it came from, and the answer the endpoint must give."""

    transaction_id: str
    row_id: int
    near_threshold: bool
    body: str
    expected: ScoreResponse

    def __post_init__(self) -> None:
        if not isinstance(self.expected, ScoreResponse):
            raise TypeError("expected must be a ScoreResponse")
        if self.expected.transaction_id != self.transaction_id:
            raise ValueError("the expected answer must hold the case's transaction ID")
        if not _is_count(self.row_id):
            raise ValueError("row_id must be an integer of 0 or more")
        if not isinstance(self.near_threshold, bool):
            raise TypeError("near_threshold must be a bool")
        if not isinstance(self.body, str):
            raise TypeError("body must be text")
        try:
            payment = parse_payment(self.body)
        except PaymentRefused as error:
            raise ValueError(f"the body is not a valid payment: {error}") from None
        if payment.transaction_id != self.transaction_id:
            raise ValueError("the body must hold the case's transaction ID")


@dataclass(frozen=True)
class ReplayPlan:
    """The cases to replay against the endpoint, from the reference scores of one evaluation.

    `fraud_cases` says how many cases are fraud; the plan holds no labels.
    """

    split_id: str
    model_version: str
    threshold: float
    fraud_cases: int
    cases: tuple[ReplayCase, ...]

    def __post_init__(self) -> None:
        if not _is_hex64(self.split_id):
            raise ValueError("split_id must be 64 lowercase hexadecimal characters")
        _check_text("model_version", self.model_version)
        threshold = _finite("threshold", self.threshold)
        if not isinstance(self.cases, tuple | list):
            raise TypeError("cases must be a tuple of ReplayCase")
        cases = tuple(self.cases)
        if not cases or not all(isinstance(case, ReplayCase) for case in cases):
            raise ValueError("a plan needs at least one ReplayCase")
        if len({case.transaction_id for case in cases}) != len(cases):
            raise ValueError("every case needs its own transaction ID")
        if len({case.row_id for case in cases}) != len(cases):
            raise ValueError("every case needs its own test row")
        for case in cases:
            expected = case.expected
            if expected.model_version != self.model_version:
                raise ValueError("every expected answer must hold the plan's model version")
            if expected.review_flag != (expected.score >= threshold):
                raise ValueError("every expected flag must be score >= threshold")
        if not _is_count(self.fraud_cases, minimum=1) or self.fraud_cases >= len(cases):
            raise ValueError("the cases must hold both classes")
        object.__setattr__(self, "threshold", threshold)
        object.__setattr__(self, "cases", cases)

    def _body(self) -> dict[str, Any]:
        return {
            "format": REPLAY_FORMAT,
            "split_id": self.split_id,
            "model_version": self.model_version,
            "threshold": self.threshold,
            "fraud_cases": self.fraud_cases,
            "cases": [
                {
                    "transaction_id": case.transaction_id,
                    "row_id": case.row_id,
                    "near_threshold": case.near_threshold,
                    "body": case.body,
                    "expected": {
                        "score": case.expected.score,
                        "review_flag": case.expected.review_flag,
                    },
                }
                for case in self.cases
            ],
        }

    @property
    def plan_id(self) -> str:
        """SHA-256 of the other saved fields. A name, not proof of who made the plan."""
        return _digest(self._body())

    def to_json(self) -> str:
        """The text of `replay_plan.json`. The same plan always gives the same text."""
        body = {**self._body(), "plan_id": self.plan_id}
        return json.dumps(body, indent=2, sort_keys=True, allow_nan=False) + "\n"

    @classmethod
    def from_json(cls, text: str | bytes, *, expected_id: str) -> "ReplayPlan":
        """Read a saved plan, and trust it only if its `plan_id` is expected_id."""
        if not _is_hex64(expected_id):
            raise ReplayRefused("expected_id must be 64 lowercase hexadecimal characters")
        name = PLAN_NAME
        try:
            data = _loads(text, MAX_PLAN_BYTES, name, parse_float=float, parse_int=int)
        except _Unreadable as error:
            raise ReplayRefused(str(error)) from None
        if not isinstance(data, dict) or set(data) != {*_PLAN_KEYS, "plan_id"}:
            raise ReplayRefused(f"{name}: needs exactly the fields of {REPLAY_FORMAT}")
        plan_id = data.pop("plan_id")
        try:
            digest = _digest(data)
        except (TypeError, ValueError, RecursionError):
            raise ReplayRefused(f"{name}: the plan's contents are not valid") from None
        if plan_id != digest:
            raise ReplayRefused(f"{name}: its content does not match its plan_id")
        if plan_id != expected_id:
            raise ReplayRefused(f"{name}: this is not the expected plan")
        if data["format"] != REPLAY_FORMAT:
            raise ReplayRefused(f"{name}: not a plan of format {REPLAY_FORMAT}")
        cases = data["cases"]
        if not isinstance(cases, list) or not all(
            isinstance(case, dict)
            and set(case) == _CASE_KEYS
            and isinstance(case["expected"], dict)
            and set(case["expected"]) == _EXPECTED_KEYS
            for case in cases
        ):
            raise ReplayRefused(f"{name}: every case needs exactly the fields of {REPLAY_FORMAT}")
        floats = [data["threshold"], *(case["expected"]["score"] for case in cases)]
        if not all(type(value) is float for value in floats):
            raise ReplayRefused(f"{name}: the threshold and scores must be floats")
        try:
            plan = cls(
                split_id=data["split_id"],
                model_version=data["model_version"],
                threshold=data["threshold"],
                fraud_cases=data["fraud_cases"],
                cases=tuple(
                    ReplayCase(
                        transaction_id=case["transaction_id"],
                        row_id=case["row_id"],
                        near_threshold=case["near_threshold"],
                        body=case["body"],
                        expected=ScoreResponse(
                            transaction_id=case["transaction_id"],
                            model_version=data["model_version"],
                            score=case["expected"]["score"],
                            review_flag=case["expected"]["review_flag"],
                        ),
                    )
                    for case in cases
                ),
            )
        except (TypeError, ValueError):
            raise ReplayRefused(f"{name}: the plan's contents are not valid") from None
        if plan.plan_id != plan_id:
            raise ReplayRefused(f"{name}: the plan's contents are not valid")
        return plan


def _farthest_first(rows: np.ndarray, row_ids: np.ndarray, distance: np.ndarray) -> np.ndarray:
    return rows[np.lexsort((row_ids[rows], -distance[rows]))]


def _pick(
    row_ids: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    split_id: str,
    *,
    size: int,
    near: int,
) -> list[tuple[int, bool]]:
    """Positions of the replay rows in row ID order, each with whether it is a near case.

    A row within `REPLAY_TOLERANCE` of the threshold could change flag within the tolerance, so
    such rows are used only when needed: to keep a class the other rows miss, or to make up size.
    Near cases are the rows outside that band closest to the threshold, near // 2 below it and the
    rest above where there are enough. The rest are half fraud where there are enough, in
    `replay._order`. With near <= size - 2, both classes are always picked.
    """
    with np.errstate(over="ignore"):
        distance = np.abs(scores - threshold)
    outside = distance > REPLAY_TOLERANCE
    pool = outside.copy()
    for label in (0, 1):
        group = labels == label
        if group.any() and not (pool & group).any():
            pool[_farthest_first(np.flatnonzero(group), row_ids, distance)[0]] = True
    shortfall = size - int(pool.sum())
    if shortfall > 0:
        pool[_farthest_first(np.flatnonzero(~pool), row_ids, distance)[:shortfall]] = True

    sides = []
    for side in (outside & (scores < threshold), outside & (scores >= threshold)):
        rows = np.flatnonzero(side)
        sides.append(rows[np.lexsort((row_ids[rows], distance[rows]))])
    below, above = sides
    below_count = min(below.size, near // 2)
    above_count = min(above.size, near - below_count)
    below_count = min(below.size, near - above_count)
    near_rows = [*below[:below_count].tolist(), *above[:above_count].tolist()]

    left = pool.copy()
    left[near_rows] = False
    count = size - len(near_rows)
    fraud = np.flatnonzero(left & (labels == 1))
    legitimate = np.flatnonzero(left & (labels == 0))
    fraud_count = min(fraud.size, count // 2)
    legitimate_count = min(legitimate.size, count - fraud_count)
    fraud_count = min(fraud.size, count - legitimate_count)
    fill = [
        int(group[position])
        for group, taken in ((fraud, fraud_count), (legitimate, legitimate_count))
        for position in _order(split_id, row_ids[group])[:taken]
    ]
    near_set = set(near_rows)
    picked = sorted(near_rows + fill, key=lambda position: int(row_ids[position]))
    return [(position, position in near_set) for position in picked]


def replay_plan(
    reference: ReferenceScores, *, size: int = REPLAY_SIZE, near: int = REPLAY_NEAR
) -> ReplayPlan:
    """Pick size test rows to replay against the endpoint, and their recorded answers.

    Only rows the contract scored are picked, never one it refused (D-124). Every case is scored
    again, alone, through `score_payment`, and the plan is refused if any answer's flag differs
    or its score differs by more than `REPLAY_TOLERANCE`.
    """
    if not isinstance(reference, ReferenceScores):
        raise TypeError("replay_plan needs the ReferenceScores from evaluate_with_reference")
    if not _is_count(size, minimum=2):
        raise ValueError("size must be an integer of 2 or more")
    if not _is_count(near) or near > size - 2:
        raise ValueError(f"near must be an integer from 0 to {size - 2}")
    test, model = reference.evaluation.test, reference.model
    if test.rows < size:
        raise ReplayRefused(f"the test partition has {test.rows} rows, fewer than {size}")
    if test.labels.all() or not test.labels.any():
        raise ReplayRefused("the test rows need both classes")
    scored = np.flatnonzero(~reference.refused)
    if scored.size < size:
        raise ReplayRefused(f"the model scored {scored.size} test rows, fewer than {size}")
    labels = test.labels[scored]
    if labels.all() or not labels.any():
        raise ReplayRefused("the test rows the model scored need both classes")
    picks = [
        (int(scored[position]), near_threshold)
        for position, near_threshold in _pick(
            test.row_ids[scored],
            labels,
            reference.scores[scored],
            model.threshold,
            test.split_id,
            size=size,
            near=near,
        )
    ]
    cases = []
    for number, (position, near_threshold) in enumerate(picks):
        transaction_id = f"replay-{number:03d}"
        values = (float(value) for value in test.features[position].tolist())
        payment = {"transaction_id": transaction_id, **dict(zip(RAW_COLUMNS, values, strict=True))}
        score = float(reference.scores[position])
        cases.append(
            ReplayCase(
                transaction_id=transaction_id,
                row_id=int(test.row_ids[position]),
                near_threshold=near_threshold,
                body=json.dumps(payment, allow_nan=False),
                expected=ScoreResponse(
                    transaction_id, model.model_version, score, score >= model.threshold
                ),
            )
        )
    plan = ReplayPlan(
        split_id=test.split_id,
        model_version=model.model_version,
        threshold=model.threshold,
        fraud_cases=int(sum(int(test.labels[position]) for position, _ in picks)),
        cases=tuple(cases),
    )
    for number, case in enumerate(plan.cases):
        try:
            answer = model.score_payment(case.body)
        except PaymentRefused:
            raise ReplayRefused(
                f"case {number} ({case.transaction_id}): scored alone, the model refuses it"
            ) from None
        difference = abs(answer.score - case.expected.score)
        if answer.review_flag != case.expected.review_flag or not difference <= REPLAY_TOLERANCE:
            raise ReplayRefused(
                f"case {number} ({case.transaction_id}): scored alone, the model does not give "
                "the score it gave in the evaluation"
            )
    return plan


@dataclass(frozen=True)
class ReplayReport:
    """The result of a replay. Mismatches name the case and the field, never what was received."""

    passed: bool
    cases: int
    mismatches: tuple[str, ...]
    max_score_difference: float


def _compare(case: ReplayCase, pair: object, threshold: float) -> tuple[list[str], float]:
    try:
        status, answer = pair
    except (TypeError, ValueError):
        return ["the answer is not a (status, text) pair"], math.inf
    if isinstance(status, bool) or not isinstance(status, int) or status != 200:
        return ["the status is not 200"], math.inf
    try:
        data = _loads(answer, MAX_ANSWER_BYTES, "the answer", parse_float=float, parse_int=float)
    except _Unreadable as error:
        return [str(error)], math.inf
    if not isinstance(data, dict) or set(data) != set(RESPONSE_FIELDS):
        return [f"the answer must hold exactly {', '.join(RESPONSE_FIELDS)}"], math.inf
    try:
        received = ScoreResponse(**data)
    except (TypeError, ValueError):
        return ["the answer's fields have the wrong types"], math.inf
    expected = case.expected
    problems = [
        f"{name} differs"
        for name in ("transaction_id", "model_version", "review_flag")
        if getattr(received, name) != getattr(expected, name)
    ]
    # A score in the tolerance band around the threshold can sit on the other side of it (#72).
    if received.review_flag != (received.score >= threshold):
        problems.append("review_flag does not match the score")
    difference = abs(received.score - expected.score)
    if not difference <= REPLAY_TOLERANCE:
        problems.append(f"score differs by more than {REPLAY_TOLERANCE:.5f}")
    return problems, difference


def compare_replay(plan: ReplayPlan, received: Sequence[tuple[int, str | bytes]]) -> ReplayReport:
    """Check the endpoint's answers, one `(status, text)` pair per case in plan order.

    Each answer must be status 200 with exactly `RESPONSE_FIELDS`, the case's ID, version and flag,
    and a score within `REPLAY_TOLERANCE` of the recorded one. Its flag must also be its own
    score >= the plan's threshold, so a score inside the band on the other side of the threshold
    fails even with the recorded flag.
    """
    if not isinstance(plan, ReplayPlan):
        raise TypeError("compare_replay needs a ReplayPlan")
    answers = list(received)
    total = len(plan.cases)
    if len(answers) != total:
        message = f"expected {total} answers, got {len(answers)}"
        return ReplayReport(False, total, (message,), math.inf)
    mismatches: list[str] = []
    largest = 0.0
    for number, (case, pair) in enumerate(zip(plan.cases, answers, strict=True)):
        problems, difference = _compare(case, pair, plan.threshold)
        largest = max(largest, difference)
        mismatches.extend(f"case {number} ({case.transaction_id}): {p}" for p in problems)
    return ReplayReport(not mismatches, total, tuple(mismatches), largest)
