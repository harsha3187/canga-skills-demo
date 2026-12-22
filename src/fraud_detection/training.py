"""Train a fraud classifier with early stopping on validation average precision.

Decision #8 fixes the procedure: AdamW with a learning rate from 0.0001 to 0.003, at most 50
epochs, and early stopping once validation average precision (AP) has not improved for 5 epochs in
a row, keeping the weights from the best epoch. Imbalance treatments change the training rows and
loss only; validation rows are scored as given, at their natural fraud rate. A validation row the
scoring contract refuses is never scored: the caller holds it back, and the epoch AP counts it
flagged at LARGEST_SCORE, as the validation report does (#128).

Decision #9 caps each Azure ML run at 60 minutes. A caller can pass a time budget: training then
stops before an epoch that, taking as long as the slowest epoch so far, would end after the budget,
and still returns the best epoch's weights instead of losing them to a timeout.

A run whose training loss, weights, optimizer state or validation logits stop being finite has
diverged: training stops there, drops that epoch and returns its best earlier epoch, or raises
TrainingDiverged when no epoch finished.
"""

import math
import numbers
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import ArrayLike
from torch import nn

from fraud_detection.evaluation import LARGEST_SCORE
from fraud_detection.imbalance import (
    IMBALANCE_OPTIONS,
    ImbalanceOption,
    make_loss,
    oversample_minority,
)
from fraud_detection.metrics import average_precision

MAX_EPOCHS = 50
PATIENCE = 5
MIN_LEARNING_RATE = 1e-4
MAX_LEARNING_RATE = 3e-3
# Every option accepts these seeds: NumPy refuses negative seeds, and PyTorch tops out at 2**64 - 1.
MAX_SEED = 2**32 - 1


def _is_integer(value: object) -> bool:
    # True is an Integral too, but a flag is never a count.
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


@dataclass(frozen=True)
class TrainingConfig:
    """Settings for one training run, checked against the ranges decision #8 approves."""

    imbalance: ImbalanceOption = "standard"
    seed: int = 0
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2
    batch_size: int = 512
    max_epochs: int = MAX_EPOCHS
    focal_gamma: float = 2.0
    oversample_ratio: float = 1.0

    def __post_init__(self) -> None:
        if self.imbalance not in IMBALANCE_OPTIONS:
            raise ValueError(
                f"unknown imbalance option {self.imbalance!r}; expected one of {IMBALANCE_OPTIONS}"
            )
        if not (_is_integer(self.seed) and 0 <= self.seed <= MAX_SEED):
            raise ValueError(f"seed must be an integer from 0 to {MAX_SEED}, got {self.seed!r}")
        # PyTorch's generators refuse NumPy integers, so keep a plain int.
        object.__setattr__(self, "seed", int(self.seed))
        if not MIN_LEARNING_RATE <= self.learning_rate <= MAX_LEARNING_RATE:
            raise ValueError(
                f"learning_rate must be from {MIN_LEARNING_RATE} to {MAX_LEARNING_RATE}, "
                f"got {self.learning_rate}"
            )
        if not (_is_integer(self.max_epochs) and 1 <= self.max_epochs <= MAX_EPOCHS):
            raise ValueError(
                f"max_epochs must be an integer from 1 to {MAX_EPOCHS}, got {self.max_epochs!r}"
            )
        if not (_is_integer(self.batch_size) and self.batch_size >= 1):
            raise ValueError(f"batch_size must be an integer of 1 or more, got {self.batch_size!r}")
        # Plain ints, like the seed, so a NumPy count reaches loops and records as a Python int.
        object.__setattr__(self, "max_epochs", int(self.max_epochs))
        object.__setattr__(self, "batch_size", int(self.batch_size))
        if not (math.isfinite(self.weight_decay) and self.weight_decay >= 0):
            raise ValueError(f"weight_decay must be finite and 0 or more, got {self.weight_decay}")
        if not (math.isfinite(self.focal_gamma) and self.focal_gamma >= 0):
            raise ValueError(f"focal_gamma must be finite and 0 or more, got {self.focal_gamma}")
        if not 0 < self.oversample_ratio <= 1:
            raise ValueError(
                f"oversample_ratio must be above 0 and at most 1, got {self.oversample_ratio}"
            )


@dataclass(frozen=True)
class EpochResult:
    epoch: int
    train_loss: float
    validation_average_precision: float


@dataclass(frozen=True)
class TrainingResult:
    """The trained model, holding the best epoch's weights and in eval mode, and its history.

    `stopped_early` means patience ended training before max_epochs; `stopped_for_time` means the
    time budget did, so the run did not finish its planned training. `diverged` means the training
    loss, the weights, the optimizer state or the validation logits stopped being finite in the
    epoch after the last one in `history`; that epoch is dropped and the best finished one kept.
    The time budget and divergence are checked as training goes, and whichever is found first ends
    the run, so at most one of the three flags is set.
    """

    model: nn.Module
    best_epoch: int
    best_validation_average_precision: float
    history: tuple[EpochResult, ...]
    stopped_early: bool
    stopped_for_time: bool = False
    diverged: bool = False


class TimeBudgetExhausted(RuntimeError):
    """The time budget ran out before the first epoch finished, so there are no weights to keep."""


class TrainingDiverged(RuntimeError):
    """Training diverged before the first epoch finished, so there are no weights to keep."""


class _EpochTimer:
    """Tells a training loop whether it may start another epoch or batch within its time budget.

    Before each epoch after the first, `next_epoch_fits` is False once the time since the timer
    started, plus the slowest epoch so far, would pass the budget. Before each batch,
    `out_of_time` is True once the budget has passed, so the loop drops the unfinished epoch and
    keeps its best finished one; with no finished epoch it raises TimeBudgetExhausted instead.
    No budget means there is always time.
    """

    def __init__(self, budget_seconds: float | None, clock: Callable[[], float]) -> None:
        if budget_seconds is not None and (
            isinstance(budget_seconds, bool)
            or not isinstance(budget_seconds, numbers.Real)
            or not math.isfinite(budget_seconds)
            or budget_seconds <= 0
        ):
            raise ValueError(
                f"time_budget_seconds must be None or a finite number above 0, "
                f"got {budget_seconds!r}"
            )
        self._budget = budget_seconds
        self._clock = clock
        self._start = clock()
        self._epoch_start = self._start
        self._slowest = 0.0
        self._epochs = 0

    def next_epoch_fits(self) -> bool:
        now = self._clock()
        budget, slowest = self._budget, self._slowest
        if budget is not None and self._epochs and now - self._start + slowest > budget:
            return False
        self._epoch_start = now
        return True

    def out_of_time(self) -> bool:
        if self._budget is None or self._clock() - self._start <= self._budget:
            return False
        if not self._epochs:
            raise TimeBudgetExhausted(
                f"the {self._budget:g} s time budget ran out before the first epoch finished"
            )
        return True

    def end_epoch(self) -> None:
        self._slowest = max(self._slowest, self._clock() - self._epoch_start)
        self._epochs += 1


def _as_features(features: ArrayLike, name: str) -> np.ndarray:
    # Writeable as well as C-contiguous float32: torch.from_numpy warns on a read-only array.
    # A plain ndarray ("E"), so a masked array cannot hide a NaN from the finite check below.
    x = np.require(features, dtype=np.float32, requirements=["C", "W", "E"])
    if x.ndim != 2:
        raise ValueError(f"{name} must be 2-D (rows, features), got shape {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError(f"{name} must be finite in float32")
    return x


def _as_labels(
    labels: ArrayLike, n_rows: int, name: str, *, both_classes: bool = True
) -> np.ndarray:
    # np.asarray drops a mask, so a hidden label would train or score as a plain 0 or 1.
    if np.ma.isMaskedArray(labels):
        raise ValueError(f"{name} must not be a masked array")
    y = np.asarray(labels)
    if y.ndim != 1 or y.size != n_rows:
        raise ValueError(f"{name} must be 1-D with one label per row ({n_rows}), got {y.shape}")
    if not np.isin(y, (0, 1)).all():
        raise ValueError(f"{name} must be 0 or 1")
    if both_classes and np.unique(y).size != 2:
        raise ValueError(f"{name} need both fraud and legitimate rows")
    return np.require(y, dtype=np.float32, requirements=["C", "W"])


def _epoch_labels(labels: ArrayLike, n_rows: int, refused_labels: ArrayLike) -> np.ndarray:
    """The labels each epoch's AP is computed on: the scored validation rows', then the refused.

    A refused row is one the scoring contract refuses (D-123, then D-45). The caller never gives
    it to the model, and the epoch AP counts it flagged at `LARGEST_SCORE`, as `score_validation`
    does (#128). Both classes must be among all the rows, refused ones included.
    """
    scored = _as_labels(labels, n_rows, "validation_labels", both_classes=False)
    refused = _as_labels(
        refused_labels, np.size(refused_labels), "refused_validation_labels", both_classes=False
    )
    every = np.concatenate([scored, refused])
    if np.unique(every).size != 2:
        raise ValueError(
            "validation_labels need both fraud and legitimate rows, refused rows included"
        )
    return every


def _epoch_average_precision(every_label: np.ndarray, scores: np.ndarray) -> float:
    """AP of the scored rows' scores, with each refused row after them scoring `LARGEST_SCORE`."""
    refused = np.full(every_label.size - scores.size, LARGEST_SCORE)
    return average_precision(every_label, np.concatenate([scores, refused]))


def _all_finite(tensors: Iterable[torch.Tensor]) -> bool:
    return all(bool(torch.isfinite(tensor).all()) for tensor in tensors)


def _optimizer_tensors(optimizer: torch.optim.Optimizer) -> Iterator[torch.Tensor]:
    """Each tensor the optimizer keeps for a parameter, such as AdamW's running averages.

    AdamW keeps a running average of each squared gradient. In PyTorch's float32 AdamW it overflows
    to inf for a gradient above about 5.8e20 in one step from a fresh state, or for a steady one
    above about 1.8e19 over many steps. The gradient part of that weight's update can then be 0 for
    the rest of the run while the loss, the gradients and the weights all stay finite, so training
    loops check these tensors after each step too.
    """
    for state in optimizer.state.values():
        yield from (value for value in state.values() if isinstance(value, torch.Tensor))


def _logits(model: nn.Module, features: ArrayLike, batch_size: int = 4096) -> np.ndarray:
    """The model's raw float64 logits, NaN and infinity included, in eval mode without gradients."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be 1 or more, got {batch_size}")
    x = _as_features(features, "features")
    if x.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    model.eval()
    with torch.no_grad():
        logits = [
            model(torch.from_numpy(x[start : start + batch_size]))
            for start in range(0, x.shape[0], batch_size)
        ]
    return torch.cat(logits).to(torch.float64).numpy()


def predict_logits(model: nn.Module, features: ArrayLike, *, batch_size: int = 4096) -> np.ndarray:
    """Return the model's logit for each row as float64, in eval mode and without gradients.

    No logit is ever NaN or infinite. A float32 network gives those only when it overflows, on a
    row far outside anything it was trained on, so such a row gets LARGEST_SCORE instead: above
    every real logit, and so flagged for review at any threshold. An extreme row can still give a
    finite logit, even a strongly negative one, so this does not make such rows safe; the scoring
    contract does that by refusing rows outside the train range (D-123) and features beyond
    scoring.MAX_STANDARDIZED before the model sees them.
    """
    logits = _logits(model, features, batch_size)
    return np.nan_to_num(logits, nan=LARGEST_SCORE, posinf=LARGEST_SCORE, neginf=LARGEST_SCORE)


def predict_scores(model: nn.Module, features: ArrayLike, *, batch_size: int = 4096) -> np.ndarray:
    """Return the sigmoid of each row's logit, from 0 to 1; higher means more risk.

    The score is not a calibrated probability: weighted, focal and oversampled training all shift
    it. It also saturates: in float64 every logit from about 37 up gives exactly 1.0, so rows that
    the logits still rank become a tie. A row whose logit predict_logits caps scores 1.0, never NaN.
    Rank rows, choose thresholds and compare models on predict_logits; use these scores only where a
    0 to 1 value is needed.
    """
    logits = predict_logits(model, features, batch_size=batch_size)
    return torch.sigmoid(torch.from_numpy(logits)).numpy()


def train_model(
    model: nn.Module,
    config: TrainingConfig,
    train_features: ArrayLike,
    train_labels: ArrayLike,
    validation_features: ArrayLike,
    validation_labels: ArrayLike,
    *,
    time_budget_seconds: float | None = None,
    clock: Callable[[], float] = time.monotonic,
    refused_validation_labels: ArrayLike = (),
) -> TrainingResult:
    """Train model in place and return it with the weights of its best validation epoch.

    The same model weights, config and data give the same result, whatever the caller's global
    random state, which is left unchanged. With time_budget_seconds, training stops before an epoch
    that would likely end after the budget, measured on clock from this call. If the training loss,
    the weights, the optimizer state or the validation logits stop being finite, training stops,
    drops that epoch and keeps the best earlier one; with no earlier epoch it raises
    TrainingDiverged.

    `refused_validation_labels` are the labels of the validation rows the scoring contract refused
    (#128). They have no features here, because the model never sees them; each epoch's AP counts
    them flagged at `LARGEST_SCORE`, as `score_validation` will.
    """
    timer = _EpochTimer(time_budget_seconds, clock)
    train_x = _as_features(train_features, "train_features")
    train_y = _as_labels(train_labels, train_x.shape[0], "train_labels")
    validation_x = _as_features(validation_features, "validation_features")
    epoch_y = _epoch_labels(validation_labels, validation_x.shape[0], refused_validation_labels)
    if validation_x.shape[1] != train_x.shape[1]:
        raise ValueError(
            f"train and validation features need the same columns, "
            f"got {train_x.shape[1]} and {validation_x.shape[1]}"
        )
    model_features = getattr(model, "n_features", train_x.shape[1])
    if train_x.shape[1] != model_features:
        raise ValueError(f"model expects {model_features} features, got {train_x.shape[1]}")

    # The loss sees the original training labels; oversampled rows only form the batches.
    loss_function = make_loss(config.imbalance, train_y, focal_gamma=config.focal_gamma)
    batch_x, batch_y = train_x, train_y
    if config.imbalance == "oversample":
        batch_x, batch_y = oversample_minority(
            train_x, train_y, ratio=config.oversample_ratio, seed=config.seed
        )
    batch_features, batch_labels = torch.from_numpy(batch_x), torch.from_numpy(batch_y)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    # Shuffling has its own generator, so the global one, which dropout uses, follows the seed.
    shuffle = torch.Generator().manual_seed(config.seed)

    history: list[EpochResult] = []
    best_average_precision = -math.inf
    best_epoch = 0
    best_state: dict[str, torch.Tensor] = {}
    epochs_without_improvement = 0
    stopped_for_time = False
    # What stopped being finite, once training diverges.
    diverged: str | None = None
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config.seed)
        for epoch in range(1, config.max_epochs + 1):
            if not timer.next_epoch_fits():
                stopped_for_time = True
                break
            # Validation scoring at the end of each epoch leaves the model in eval mode.
            model.train()
            order = torch.randperm(batch_labels.shape[0], generator=shuffle)
            loss_total = 0.0
            for start in range(0, order.shape[0], config.batch_size):
                if timer.out_of_time():
                    stopped_for_time = True
                    break
                rows = order[start : start + config.batch_size]
                optimizer.zero_grad()
                loss = loss_function(model(batch_features[rows]), batch_labels[rows])
                # Stop before backward, which could turn every weight NaN.
                if not torch.isfinite(loss):
                    diverged = "training loss"
                    break
                loss.backward()
                optimizer.step()
                # An overflowed running average stalls training without any other value going bad.
                if not _all_finite(_optimizer_tensors(optimizer)):
                    diverged = "optimizer state"
                    break
                loss_total += loss.item() * rows.shape[0]
            if stopped_for_time or diverged:
                break

            # Scoring may fail on weights that are not finite, so check them before it, and again
            # after it, just before this epoch can become the best one kept.
            if not _all_finite(model.parameters()):
                diverged = "weights"
                break
            # Raw logits: predict_logits would hide a NaN or infinite one, and so the divergence.
            logits = _logits(model, validation_x)
            if not _all_finite(model.parameters()):
                diverged = "weights"
                break
            if not np.isfinite(logits).all():
                diverged = "validation logits"
                break
            validation_ap = _epoch_average_precision(epoch_y, logits)
            history.append(EpochResult(epoch, loss_total / order.shape[0], validation_ap))
            timer.end_epoch()
            if validation_ap > best_average_precision:
                best_average_precision, best_epoch = validation_ap, epoch
                best_state = {key: value.clone() for key, value in model.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement == PATIENCE:
                    break

    if diverged and not history:
        raise TrainingDiverged(
            f"training diverged in the first epoch: the {diverged} stopped being finite, "
            "so there is no best epoch to keep"
        )
    model.load_state_dict(best_state)
    if diverged:
        # The dropped epoch's gradients belong to other weights and may not be finite either.
        model.zero_grad(set_to_none=True)
    model.eval()
    return TrainingResult(
        model=model,
        best_epoch=best_epoch,
        best_validation_average_precision=best_average_precision,
        history=tuple(history),
        stopped_early=not stopped_for_time and not diverged and len(history) < config.max_epochs,
        stopped_for_time=stopped_for_time,
        diverged=diverged is not None,
    )
