"""The three feature sets of decision #7, and their standardization, fitted on train only.

Every set starts with `V1` to `V28` and never holds `Class`, a row or transaction ID, or raw `Time`:

- `raw_amount` adds `Amount`.
- `log_amount` adds `log1p_Amount`, the natural log of 1 + `Amount`.
- `log_amount_daily_cycle` adds `log1p_Amount`, then `Time_day_sin` and `Time_day_cos`, the place
  of `Time` in a 24-hour cycle. `Time` counts seconds from the dataset's first transaction, so the
  cycle starts at that moment, not at midnight.

Each output column is standardized with the mean and population standard deviation of the train
partition. A `FeatureTransform` holds those numbers. Training applies it to partition rows, and the
endpoint applies it to one payload at a time, through the same code. It is saved as
`feature_transform.json` and loaded only when its `transform_id` is the one the caller expects.

The transform also holds the train range (#71, #109, D-123): the largest train `Amount`, and for
each of `V1` to `V28` the largest distance of a train value from the train mean.
`outside_train_range` finds raw rows with an `Amount` above `AMOUNT_MARGIN` times the first, or a V
further than `V_MARGIN` times the second from the mean. The scoring contract refuses those rows.
"""

import contextlib
import hashlib
import json
import math
import numbers
import os
import tempfile
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args

import numpy as np
from numpy.typing import ArrayLike

from fraud_detection.splitting.partitions import (
    PartitionData,
    SplitRefused,
    _finite_float,
    _is_count,
    _is_hex64,
    _read_bounded,
    _refuse_constant,
    _unique_keys,
)
from fraud_detection.synthetic import FEATURE_COLUMNS

FeatureSetName = Literal["raw_amount", "log_amount", "log_amount_daily_cycle"]
FEATURE_SETS: tuple[FeatureSetName, ...] = get_args(FeatureSetName)
RAW_COLUMNS: tuple[str, ...] = FEATURE_COLUMNS
SECONDS_PER_DAY = 86400
TRANSFORM_NAME = "feature_transform.json"
TRANSFORM_FORMAT = 2
MAX_TRANSFORM_BYTES = 1 << 16
# The owner's bounds (#71, #109): a raw `Amount` up to 2 times the largest train `Amount`, and a V
# up to 5 times its largest train distance from the train mean, on either side, are inside.
AMOUNT_MARGIN = 2.0
V_MARGIN = 5.0

_TIME = RAW_COLUMNS.index("Time")
_AMOUNT = RAW_COLUMNS.index("Amount")
_V = slice(_TIME + 1, _AMOUNT)
_V_NAMES = RAW_COLUMNS[_V]
_N_V = len(_V_NAMES)
# The order outside_train_range checks raw columns in: Amount, then V1 to V28.
_BOUNDED = np.array([_AMOUNT, *range(_V.start, _V.stop)])
_NAMES: dict[str, tuple[str, ...]] = {
    "raw_amount": (*_V_NAMES, "Amount"),
    "log_amount": (*_V_NAMES, "log1p_Amount"),
    "log_amount_daily_cycle": (*_V_NAMES, "log1p_Amount", "Time_day_sin", "Time_day_cos"),
}
_FLOAT32_MAX = float(np.finfo(np.float32).max)
_KEYS = {
    "format",
    "feature_set",
    "input_columns",
    "features",
    "mean",
    "scale",
    "train_range",
    "fitted_on",
}
_FITTED_ON_KEYS = {"partition", "split_id", "rows"}
_TRAIN_RANGE_KEYS = {"max_amount", "max_v_distance"}


class TransformRefused(ValueError):
    """A fit asks for rows other than train, or a saved transform is not the expected one."""


def feature_names(feature_set: FeatureSetName) -> tuple[str, ...]:
    """The output columns of feature_set, in the order a network sees them."""
    if not isinstance(feature_set, str) or feature_set not in _NAMES:
        raise ValueError(f"feature_set must be one of {', '.join(FEATURE_SETS)}")
    return _NAMES[feature_set]


def raw_features(payloads: Iterable[Mapping[str, object]]) -> np.ndarray:
    """Turn payloads, each a mapping of the 30 `RAW_COLUMNS` to numbers, into a (rows, 30) array.

    Payloads come from outside, so an error names the payload's position, never a field or value.
    `FeatureTransform.apply` checks the values themselves.
    """
    expected = set(RAW_COLUMNS)
    rows: list[list[float]] = []
    for position, payload in enumerate(payloads):
        where = f"payload {position}"
        if not isinstance(payload, Mapping) or set(payload) != expected:
            raise ValueError(f"{where}: must hold exactly the {len(RAW_COLUMNS)} raw fields")
        row = []
        for column in RAW_COLUMNS:
            value = payload[column]
            if isinstance(value, bool) or not isinstance(value, numbers.Real):
                raise ValueError(f"{where}: every field must be a number")
            try:
                row.append(float(value))
            except (OverflowError, TypeError, ValueError):
                raise ValueError(f"{where}: a field is too large to be a float") from None
        rows.append(row)
    return np.array(rows, dtype=np.float64).reshape(len(rows), len(RAW_COLUMNS))


def _holds_bool(raw: ArrayLike) -> bool:
    cells = np.asarray(raw, dtype=object).ravel().tolist()
    return any(isinstance(cell, bool | np.bool_) for cell in cells)


def _check_raw(raw: ArrayLike) -> np.ndarray:
    if isinstance(raw, np.ma.MaskedArray):
        raise ValueError("raw features must not be a masked array")
    try:
        values = np.asarray(raw)
    except ValueError:
        raise ValueError("raw features must be a table of numbers") from None
    # Integers and floats only. This refuses bools, complex numbers, text and Python objects, such
    # as an int too large for any NumPy type. NumPy turns True among floats in a list into 1.0, so
    # anything that is not already an array is searched for bools too.
    if values.dtype.kind not in "iuf" or (not isinstance(raw, np.ndarray) and _holds_bool(raw)):
        raise ValueError("raw features must be integers or floats")
    if values.ndim != 2 or values.shape[1] != len(RAW_COLUMNS):
        raise ValueError(f"raw features must have shape (rows, {len(RAW_COLUMNS)}), Time first")
    # A longdouble beyond float64's range becomes inf here, and is refused below.
    with np.errstate(over="ignore", invalid="ignore"):
        floats = values.astype(np.float64, copy=False)
    finite = np.isfinite(floats).all(axis=0)
    if not finite.all():
        raise ValueError(f"raw column {RAW_COLUMNS[int(np.argmin(finite))]}: not a finite number")
    # The sign is read before narrowing, as a tiny negative longdouble becomes -0.0 in float64.
    for index in (_TIME, _AMOUNT):
        if (values[:, index] < 0).any():
            raise ValueError(f"raw column {RAW_COLUMNS[index]}: must be 0 or more")
    return floats


def _each(function: Callable[[float], float], values: np.ndarray) -> np.ndarray:
    # One value at a time through `math`, so a single payload and the same row in a batch run the
    # same C function and get the same bits. NumPy may vectorise a long array differently.
    return np.array([function(value) for value in values.tolist()], dtype=np.float64)


def _engineer(feature_set: FeatureSetName, raw: np.ndarray) -> np.ndarray:
    amount = raw[:, _AMOUNT]
    columns = [raw[:, _V], amount if feature_set == "raw_amount" else _each(math.log1p, amount)]
    if feature_set == "log_amount_daily_cycle":
        # Decision #7's angle, 2 pi Time / 86400, with Time taken modulo a day first. That step is
        # exact, so Time 0, 86400 and 172800 give the same bits.
        angle = np.mod(raw[:, _TIME], SECONDS_PER_DAY) * (2 * math.pi / SECONDS_PER_DAY)
        columns += [_each(math.sin, angle), _each(math.cos, angle)]
    return np.column_stack(columns)


def _floats(name: str, values: object, length: int, *, positive: bool) -> tuple[float, ...]:
    items = tuple(values) if isinstance(values, Iterable) else ()
    if len(items) != length or any(
        isinstance(v, bool) or not isinstance(v, numbers.Real) for v in items
    ):
        raise ValueError(f"{name} must hold {length} numbers")
    try:
        result = tuple(float(v) for v in items)
    except OverflowError:
        result = (math.inf,)
    if not all(math.isfinite(v) and (v > 0 or not positive) for v in result):
        raise ValueError(f"every {name} must be a finite number{' above 0' if positive else ''}")
    return result


def _digest(body: Mapping[str, Any]) -> str:
    text = json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def _check_id(expected_id: object) -> None:
    if not _is_hex64(expected_id):
        raise TransformRefused("expected_id must be 64 lowercase hexadecimal characters")


@dataclass(frozen=True)
class FeatureTransform:
    """One feature set's standardization: per output column, the train mean and the train scale.

    `max_amount` is the largest raw `Amount` among the train rows, and `max_v_distance` holds, for
    each of `V1` to `V28`, the largest distance of a train value from its train mean: the train
    range that `outside_train_range` checks.

    `split_id` and `train_rows` record what the fit was given. They are a claim, not proof. To prove
    a transform's origin, refit it from the verified train partition and compare `transform_id`.
    """

    feature_set: FeatureSetName
    split_id: str
    train_rows: int
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    max_amount: float
    max_v_distance: tuple[float, ...]

    def __post_init__(self) -> None:
        length = len(feature_names(self.feature_set))
        if not _is_hex64(self.split_id):
            raise ValueError("split_id must be 64 lowercase hexadecimal characters")
        if not _is_count(self.train_rows, minimum=2):
            raise ValueError("train_rows must be an integer of 2 or more")
        object.__setattr__(self, "mean", _floats("mean", self.mean, length, positive=False))
        object.__setattr__(self, "scale", _floats("scale", self.scale, length, positive=True))
        try:
            (amount,) = _floats("max_amount", (self.max_amount,), 1, positive=True)
        except ValueError:
            raise ValueError("max_amount must be a finite number above 0") from None
        object.__setattr__(self, "max_amount", amount)
        distance = _floats("max_v_distance", self.max_v_distance, _N_V, positive=True)
        object.__setattr__(self, "max_v_distance", distance)
        # A bound that overflows to infinity would switch itself off.
        largest, (lower, upper) = self._range()
        if not (math.isfinite(largest) and np.isfinite(lower).all() and np.isfinite(upper).all()):
            raise ValueError("the train range is too large to bound")

    def _range(self) -> tuple[float, tuple[np.ndarray, np.ndarray]]:
        # The largest Amount inside, and the lowest and highest V inside, as float64 numbers.
        mean = np.array(self.mean[:_N_V])
        with np.errstate(over="ignore", invalid="ignore"):
            reach = V_MARGIN * np.array(self.max_v_distance)
            return self.max_amount * AMOUNT_MARGIN, (mean - reach, mean + reach)

    @property
    def features(self) -> tuple[str, ...]:
        return feature_names(self.feature_set)

    @property
    def n_features(self) -> int:
        return len(self.features)

    def _body(self) -> dict[str, Any]:
        return {
            "format": TRANSFORM_FORMAT,
            "feature_set": self.feature_set,
            "input_columns": list(RAW_COLUMNS),
            "features": list(self.features),
            "mean": list(self.mean),
            "scale": list(self.scale),
            "train_range": {
                "max_amount": self.max_amount,
                "max_v_distance": list(self.max_v_distance),
            },
            "fitted_on": {"partition": "train", "split_id": self.split_id, "rows": self.train_rows},
        }

    @property
    def transform_id(self) -> str:
        """SHA-256 of the other saved fields, as compact JSON with sorted keys.

        It names the transform and catches accidental damage. Anyone who edits the file can
        recompute it, so it proves nothing about who made the file.
        """
        return _digest(self._body())

    def apply(self, raw: ArrayLike) -> np.ndarray:
        """Standardized features of raw rows in `RAW_COLUMNS` order, as a new array.

        Refuses negative Time or Amount, any value that is not a finite number, and any result too
        large for the float32 that the networks take.
        """
        engineered = _engineer(self.feature_set, _check_raw(raw))
        with np.errstate(over="ignore", invalid="ignore"):
            result = (engineered - np.array(self.mean)) / np.array(self.scale)
            fits = bool((np.abs(result) <= _FLOAT32_MAX).all())
        if not fits:
            raise ValueError("a standardized feature is too large for float32")
        return result

    def apply_payloads(self, payloads: Iterable[Mapping[str, object]]) -> np.ndarray:
        """`apply` to payloads, so a single payment gets the features its batch row would."""
        return self.apply(raw_features(payloads))

    def outside_train_range(self, raw: ArrayLike) -> np.ndarray:
        """Per raw row, the `RAW_COLUMNS` index of the value that puts it outside the train range.

        A row inside gets -1. An `Amount` is outside above `AMOUNT_MARGIN` times `max_amount`. A V
        is outside below its train mean minus `V_MARGIN` times its `max_v_distance`, or above the
        mean plus that, with each endpoint worked out once in float64 and itself inside. `Amount` is
        checked first, then `V1` to `V28`, and the first value outside names the row. `Time` has no
        bound. Each row is checked on its own, so it gets the same answer alone or in a batch, and
        malformed rows are refused as `apply` refuses them.
        """
        values = _check_raw(raw)
        largest, (lower, upper) = self._range()
        outside = np.column_stack(
            [values[:, _AMOUNT] > largest, (values[:, _V] < lower) | (values[:, _V] > upper)]
        )
        return np.where(outside.any(axis=1), _BOUNDED[outside.argmax(axis=1)], -1)

    def to_json(self) -> str:
        """The text of `feature_transform.json`. The same transform always gives the same text."""
        body = {**self._body(), "transform_id": self.transform_id}
        return json.dumps(body, indent=2, sort_keys=True, allow_nan=False) + "\n"

    @classmethod
    def from_json(cls, text: str | bytes, *, expected_id: str) -> "FeatureTransform":
        """Read a saved transform, and trust it only if its `transform_id` is expected_id."""
        _check_id(expected_id)
        if isinstance(text, bytes | bytearray):
            data = bytes(text)
        elif isinstance(text, str):
            data = text.encode("utf-8", errors="surrogatepass")
        else:
            raise TypeError("from_json reads str or bytes")
        if len(data) > MAX_TRANSFORM_BYTES:
            raise TransformRefused(f"{TRANSFORM_NAME}: larger than {MAX_TRANSFORM_BYTES} bytes")
        try:
            body = json.loads(
                data.decode("utf-8"),
                parse_constant=_refuse_constant,
                parse_float=_finite_float,
                object_pairs_hook=_unique_keys,
            )
        except (ValueError, RecursionError):
            raise TransformRefused(f"{TRANSFORM_NAME}: not valid JSON of finite numbers") from None
        if not isinstance(body, dict) or set(body) != {*_KEYS, "transform_id"}:
            raise TransformRefused(
                f"{TRANSFORM_NAME}: needs exactly the fields of format {TRANSFORM_FORMAT}"
            )
        rest = {key: value for key, value in body.items() if key != "transform_id"}
        if body["transform_id"] != _digest(rest):
            raise TransformRefused(f"{TRANSFORM_NAME}: its content does not match its transform_id")
        if body["transform_id"] != expected_id:
            raise TransformRefused(f"{TRANSFORM_NAME}: this is not the expected transform")
        fitted_on, feature_set = body["fitted_on"], body["feature_set"]
        name = TRANSFORM_NAME
        if type(body["format"]) is not int or body["format"] != TRANSFORM_FORMAT:
            raise TransformRefused(f"{name}: not a transform of format {TRANSFORM_FORMAT}")
        if not isinstance(feature_set, str) or feature_set not in _NAMES:
            raise TransformRefused(f"{name}: not a known feature set")
        columns = (body["input_columns"], body["features"])
        if columns != (list(RAW_COLUMNS), list(_NAMES[feature_set])):
            raise TransformRefused(f"{name}: its columns are not the feature set's")
        if not isinstance(fitted_on, dict) or set(fitted_on) != _FITTED_ON_KEYS:
            raise TransformRefused(f"{name}: fitted_on needs exactly partition, split_id and rows")
        if fitted_on["partition"] != "train" or type(fitted_on["rows"]) is not int:
            raise TransformRefused(f"{name}: not fitted on a count of train rows")
        lists = (body["mean"], body["scale"])
        if not all(isinstance(v, list) and all(type(x) is float for x in v) for v in lists):
            raise TransformRefused(f"{name}: mean and scale must be lists of floats")
        train_range = body["train_range"]
        if not isinstance(train_range, dict) or set(train_range) != _TRAIN_RANGE_KEYS:
            raise TransformRefused(
                f"{name}: train_range needs exactly max_amount and max_v_distance"
            )
        distance = train_range["max_v_distance"]
        if type(train_range["max_amount"]) is not float or not (
            isinstance(distance, list) and all(type(x) is float for x in distance)
        ):
            raise TransformRefused(f"{name}: the train range must be floats")
        try:
            return cls(
                feature_set=feature_set,
                split_id=fitted_on["split_id"],
                train_rows=fitted_on["rows"],
                mean=tuple(body["mean"]),
                scale=tuple(body["scale"]),
                max_amount=train_range["max_amount"],
                max_v_distance=tuple(distance),
            )
        except ValueError as error:
            raise TransformRefused(f"{TRANSFORM_NAME}: {error}") from None


def fit_feature_transform(feature_set: FeatureSetName, train: PartitionData) -> FeatureTransform:
    """Fit feature_set's standardization on the train partition, and refuse any other rows.

    Decision #7: the mean and population standard deviation of each output column come from all
    train rows, fraud and legitimate. Validation, test and payloads are standardized with them. The
    train range comes from the same rows, so every train row is inside it.
    train must come from `read_training_partitions`, which is the only way to get a
    `PartitionData` with role train. The same rows give the same bytes in any memory layout.
    """
    names = feature_names(feature_set)
    if not isinstance(train, PartitionData) or train.role != "train":
        raise TransformRefused("standardization is fitted on the train partition only")
    if train.rows < 2:
        raise TransformRefused("fitting needs at least 2 train rows")
    if np.shape(train.features) != (train.rows, len(RAW_COLUMNS)):
        raise TransformRefused("train features need one row of the 30 raw columns per row ID")
    # NumPy sums a Fortran-ordered column in another order, so without this the last bits of the
    # mean and scale, and so the transform_id, would depend on the input's memory layout.
    raw = _check_raw(train.features)
    engineered = np.ascontiguousarray(_engineer(feature_set, raw))
    for index, name in enumerate(names):
        # Comparing values, because a constant column can still get a tiny nonzero std.
        if (engineered[:, index] == engineered[0, index]).all():
            raise TransformRefused(f"feature {name} is constant on train, so it can't be scaled")
    with np.errstate(all="ignore"):
        mean = engineered.mean(axis=0)
        scale = engineered.std(axis=0)
        # A maximum is exact in any order, so the range doesn't depend on the memory layout either.
        distance = np.abs(engineered[:, :_N_V] - mean[:_N_V]).max(axis=0)
    if not (np.isfinite(mean).all() and np.isfinite(scale).all() and (scale > 0).all()):
        raise TransformRefused("train features are too large to standardize")
    try:
        return FeatureTransform(
            feature_set=feature_set,
            split_id=train.split_id,
            train_rows=train.rows,
            mean=tuple(mean.tolist()),
            scale=tuple(scale.tolist()),
            max_amount=float(raw[:, _AMOUNT].max()),
            max_v_distance=tuple(distance.tolist()),
        )
    except ValueError as error:
        raise TransformRefused(str(error)) from None


def save_transform(transform: FeatureTransform, folder: Path) -> Path:
    """Write transform to `folder/feature_transform.json`, through a staging file and a rename.

    A failed save removes its staging file and leaves any earlier `feature_transform.json` whole.
    """
    if not isinstance(transform, FeatureTransform):
        raise TypeError("save_transform needs a FeatureTransform")
    folder = Path(folder)
    destination = folder / TRANSFORM_NAME
    text = transform.to_json()
    prefix = f".{TRANSFORM_NAME}."
    descriptor, staging = tempfile.mkstemp(dir=folder, prefix=prefix, suffix=".partial")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staging, destination)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(staging)
        raise
    return destination


def load_transform(folder: Path, *, expected_id: str) -> FeatureTransform:
    """Read `folder/feature_transform.json`, and trust it only if its ID is expected_id.

    The expected ID comes from outside the file, for example the registered model version (#26).
    """
    _check_id(expected_id)
    try:
        data = _read_bounded(Path(folder) / TRANSFORM_NAME, limit=MAX_TRANSFORM_BYTES)
    except SplitRefused as error:
        raise TransformRefused(str(error)) from None
    return FeatureTransform.from_json(data, expected_id=expected_id)
