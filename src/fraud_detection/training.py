"""Train a fraud classifier with early stopping on validation average precision.

Decision #8 fixes the procedure: AdamW with a learning rate from 0.0001 to 0.003, at most 50
epochs, and early stopping once validation average precision (AP) has not improved for 5 epochs in
a row, keeping the weights from the best epoch. Imbalance treatments change the training rows and
loss only; validation rows are scored as given, at their natural fraud rate.
"""

import math
import numbers
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import ArrayLike
from torch import nn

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
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, numbers.Integral)
            or not 0 <= self.seed <= MAX_SEED
        ):
            raise ValueError(f"seed must be an integer from 0 to {MAX_SEED}, got {self.seed!r}")
        # PyTorch's generators refuse NumPy integers, so keep a plain int.
        object.__setattr__(self, "seed", int(self.seed))
        if not MIN_LEARNING_RATE <= self.learning_rate <= MAX_LEARNING_RATE:
            raise ValueError(
                f"learning_rate must be from {MIN_LEARNING_RATE} to {MAX_LEARNING_RATE}, "
                f"got {self.learning_rate}"
            )
        if not 1 <= self.max_epochs <= MAX_EPOCHS:
            raise ValueError(f"max_epochs must be from 1 to {MAX_EPOCHS}, got {self.max_epochs}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be 1 or more, got {self.batch_size}")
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
    """The trained model, holding the best epoch's weights and in eval mode, and its history."""

    model: nn.Module
    best_epoch: int
    best_validation_average_precision: float
    history: tuple[EpochResult, ...]
    stopped_early: bool


def _as_features(features: ArrayLike, name: str) -> np.ndarray:
    # Writeable as well as C-contiguous float32: torch.from_numpy warns on a read-only array.
    # A plain ndarray ("E"), so a masked array cannot hide a NaN from the finite check below.
    x = np.require(features, dtype=np.float32, requirements=["C", "W", "E"])
    if x.ndim != 2:
        raise ValueError(f"{name} must be 2-D (rows, features), got shape {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError(f"{name} must be finite in float32")
    return x


def _as_labels(labels: ArrayLike, n_rows: int, name: str) -> np.ndarray:
    y = np.asarray(labels)
    if y.ndim != 1 or y.size != n_rows:
        raise ValueError(f"{name} must be 1-D with one label per row ({n_rows}), got {y.shape}")
    if not np.isin(y, (0, 1)).all():
        raise ValueError(f"{name} must be 0 or 1")
    if np.unique(y).size != 2:
        raise ValueError(f"{name} need both fraud and legitimate rows")
    return np.require(y, dtype=np.float32, requirements=["C", "W"])


def predict_logits(model: nn.Module, features: ArrayLike, *, batch_size: int = 4096) -> np.ndarray:
    """Return the model's logit for each row as float64, in eval mode and without gradients."""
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


def predict_scores(model: nn.Module, features: ArrayLike, *, batch_size: int = 4096) -> np.ndarray:
    """Return the sigmoid of each row's logit, from 0 to 1; higher means more risk.

    The score is not a calibrated probability: weighted, focal and oversampled training all shift
    it. It also saturates: in float64 every logit from about 37 up gives exactly 1.0, so rows that
    the logits still rank become a tie. Rank rows, choose thresholds and compare models on
    predict_logits; use these scores only where a 0 to 1 value is needed.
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
) -> TrainingResult:
    """Train model in place and return it with the weights of its best validation epoch.

    The same model weights, config and data give the same result, whatever the caller's global
    random state, which is left unchanged.
    """
    train_x = _as_features(train_features, "train_features")
    train_y = _as_labels(train_labels, train_x.shape[0], "train_labels")
    validation_x = _as_features(validation_features, "validation_features")
    validation_y = _as_labels(validation_labels, validation_x.shape[0], "validation_labels")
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
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config.seed)
        for epoch in range(1, config.max_epochs + 1):
            # Validation scoring at the end of each epoch leaves the model in eval mode.
            model.train()
            order = torch.randperm(batch_labels.shape[0], generator=shuffle)
            loss_total = 0.0
            for start in range(0, order.shape[0], config.batch_size):
                rows = order[start : start + config.batch_size]
                optimizer.zero_grad()
                loss = loss_function(model(batch_features[rows]), batch_labels[rows])
                loss.backward()
                optimizer.step()
                loss_total += loss.item() * rows.shape[0]

            validation_ap = average_precision(validation_y, predict_logits(model, validation_x))
            history.append(EpochResult(epoch, loss_total / order.shape[0], validation_ap))
            if validation_ap > best_average_precision:
                best_average_precision, best_epoch = validation_ap, epoch
                best_state = {key: value.clone() for key, value in model.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement == PATIENCE:
                    break

    model.load_state_dict(best_state)
    model.eval()
    return TrainingResult(
        model=model,
        best_epoch=best_epoch,
        best_validation_average_precision=best_average_precision,
        history=tuple(history),
        stopped_early=len(history) < config.max_epochs,
    )
