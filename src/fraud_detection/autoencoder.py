"""A legitimate-only autoencoder, its anomaly score, and an encoder classifier fine-tuned from it.

Decision #8 adds two approaches that share one checkpoint: an autoencoder trained only on the
legitimate rows of the training split and early-stopped on validation average precision (AP) of its
anomaly score. Approach 4 scores each row by how badly the autoencoder rebuilds it, so a larger
score means more risk. Approach 5 copies the trained encoder, adds a one-logit head and fine-tunes
every layer on labeled rows with `training.train_model`, like the supervised networks.

The checkpoint is the trained `Autoencoder` held in memory; nothing is saved or loaded here.
"""

import copy
import math
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import ArrayLike
from torch import nn

from fraud_detection.metrics import average_precision
from fraud_detection.models import MAX_DROPOUT, _check_input
from fraud_detection.training import (
    MAX_EPOCHS,
    PATIENCE,
    EpochResult,
    TrainingConfig,
    _as_features,
    _as_labels,
    _EpochTimer,
)

CODE_WIDTH = 16
_HIDDEN_WIDTH = 64

# A real anomaly score can't reach this: a float32 row and its float32 reconstruction differ by at
# most about 6.8e38 per feature, so a finite score is at most about 4.6e77.
MAX_ANOMALY_SCORE = float(np.finfo(np.float64).max)


def _check_settings(n_features: int, dropout: float) -> None:
    if n_features < 1:
        raise ValueError(f"n_features must be 1 or more, got {n_features}")
    _check_dropout(dropout)


def _check_dropout(dropout: float) -> None:
    if not 0.0 <= dropout <= MAX_DROPOUT:
        raise ValueError(f"dropout must be from 0 to {MAX_DROPOUT}, got {dropout}")


def _check_reconstruction(reconstruction: torch.Tensor, rows: torch.Tensor) -> None:
    if reconstruction.shape != rows.shape:
        raise ValueError(
            f"expected a reconstruction of shape {tuple(rows.shape)}, "
            f"got {tuple(reconstruction.shape)}"
        )


def _all_finite(tensors: Iterable[torch.Tensor]) -> bool:
    return all(bool(torch.isfinite(tensor).all()) for tensor in tensors)


def _optimizer_tensors(optimizer: torch.optim.Optimizer) -> Iterator[torch.Tensor]:
    for state in optimizer.state.values():
        yield from (value for value in state.values() if isinstance(value, torch.Tensor))


class Autoencoder(nn.Module):
    """Squeeze each row into CODE_WIDTH numbers with the encoder, then rebuild it with the decoder.

    Encoder: n_features -> 64 -> 16; the decoder mirrors it. Both use ReLU and dropout.
    """

    def __init__(self, n_features: int, dropout: float) -> None:
        super().__init__()
        self.n_features = n_features
        self.encoder = nn.Sequential(
            nn.Linear(n_features, _HIDDEN_WIDTH),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(_HIDDEN_WIDTH, CODE_WIDTH),
        )
        self.decoder = nn.Sequential(
            nn.Linear(CODE_WIDTH, _HIDDEN_WIDTH),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(_HIDDEN_WIDTH, n_features),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        _check_input(features, self.n_features)
        return self.decoder(self.encoder(features))


def build_autoencoder(n_features: int, *, dropout: float, seed: int) -> Autoencoder:
    """Build an autoencoder with initial weights fixed by seed.

    The caller's global PyTorch random state is left as it was.
    """
    _check_settings(n_features, dropout)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return Autoencoder(n_features, dropout)


def predict_anomaly_scores(
    model: nn.Module, features: ArrayLike, *, batch_size: int = 4096
) -> np.ndarray:
    """Return each row's anomaly score as float64, in eval mode and without gradients.

    The score is the mean squared difference between the row and the model's reconstruction of it.
    It is zero or more, and larger means more risk. Use it as it is: it is never scaled, clipped or
    put through a sigmoid. No score is ever NaN or infinite: a row whose reconstruction error comes
    out NaN or infinite scores MAX_ANOMALY_SCORE, above every real score.

    An overflow inside the network doesn't always get that far. ReLU turns -inf into 0, so a row can
    overflow in a hidden layer and still get a finite reconstruction; it then scores its real error,
    which can be low. So this score alone doesn't make sure an extreme row goes to review. Bounding
    the features before scoring does: the scoring contract refuses a row with a feature beyond
    `scoring.MAX_STANDARDIZED` before the model sees it, and the caller sends any payment it
    couldn't score to review (#41).
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be 1 or more, got {batch_size}")
    x = _as_features(features, "features")
    if x.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    model.eval()
    errors = []
    with torch.no_grad():
        for start in range(0, x.shape[0], batch_size):
            rows = torch.from_numpy(x[start : start + batch_size])
            reconstruction = model(rows)
            _check_reconstruction(reconstruction, rows)
            errors.append((reconstruction.double() - rows.double()).square().mean(dim=1))
    scores = torch.nan_to_num(torch.cat(errors), nan=MAX_ANOMALY_SCORE, posinf=MAX_ANOMALY_SCORE)
    return scores.numpy()


@dataclass(frozen=True)
class PretrainingConfig:
    """Settings for pretraining, checked against the same ranges as `training.TrainingConfig`."""

    seed: int = 0
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2
    batch_size: int = 512
    max_epochs: int = MAX_EPOCHS

    def __post_init__(self) -> None:
        checked = TrainingConfig(
            seed=self.seed,
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
            batch_size=self.batch_size,
            max_epochs=self.max_epochs,
        )
        object.__setattr__(self, "seed", checked.seed)


@dataclass(frozen=True)
class PretrainingResult:
    """The autoencoder, holding the best epoch's weights and in eval mode, and its history.

    `legitimate_rows` were trained on; `excluded_fraud_rows` were found in the training input and
    left out. `stopped_early` means patience ended training; `stopped_for_time` means the time
    budget did.
    """

    model: Autoencoder
    best_epoch: int
    best_validation_average_precision: float
    history: tuple[EpochResult, ...]
    stopped_early: bool
    legitimate_rows: int
    excluded_fraud_rows: int
    stopped_for_time: bool = False


def _legitimate_rows(labels: ArrayLike, n_rows: int) -> np.ndarray:
    # np.asarray drops a mask, so a hidden fraud label stored as 0 would count as legitimate.
    if np.ma.isMaskedArray(labels):
        raise ValueError("train_labels must not be a masked array")
    y = np.asarray(labels)
    if y.ndim != 1 or y.size != n_rows:
        raise ValueError(
            f"train_labels must be 1-D with one label per row ({n_rows}), got {y.shape}"
        )
    if not np.isin(y, (0, 1)).all():
        raise ValueError("train_labels must be 0 or 1")
    legitimate = y == 0
    if not legitimate.any():
        raise ValueError("train_labels need at least one legitimate row")
    return legitimate


def pretrain_autoencoder(
    model: Autoencoder,
    config: PretrainingConfig,
    train_features: ArrayLike,
    train_labels: ArrayLike,
    validation_features: ArrayLike,
    validation_labels: ArrayLike,
    *,
    time_budget_seconds: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> PretrainingResult:
    """Train model in place on the legitimate training rows and return its best validation epoch.

    Training rows labelled fraud are counted and left out, so the autoencoder only learns what
    legitimate payments look like. Validation rows keep both classes: after each epoch, the AP of
    their anomaly scores picks the checkpoint, and training stops once it has not improved for
    PATIENCE epochs, or before an epoch that would likely end after time_budget_seconds. A
    ValueError stops training if the loss, the gradients, the weights or AdamW's state stop being
    finite. The same model weights, config and data give the same result, whatever the caller's
    global random state, which is left unchanged.
    """
    if not isinstance(model, Autoencoder):
        raise TypeError(f"pretrain_autoencoder needs an Autoencoder, got {type(model).__name__}")
    timer = _EpochTimer(time_budget_seconds, clock)
    train_x = _as_features(train_features, "train_features")
    legitimate = _legitimate_rows(train_labels, train_x.shape[0])
    validation_x = _as_features(validation_features, "validation_features")
    validation_y = _as_labels(validation_labels, validation_x.shape[0], "validation_labels")
    if validation_x.shape[1] != train_x.shape[1]:
        raise ValueError(
            f"train and validation features need the same columns, "
            f"got {train_x.shape[1]} and {validation_x.shape[1]}"
        )
    if train_x.shape[1] != model.n_features:
        raise ValueError(f"model expects {model.n_features} features, got {train_x.shape[1]}")

    batch_features = torch.from_numpy(train_x[legitimate])
    n_legitimate = batch_features.shape[0]
    loss_function = nn.MSELoss()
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
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config.seed)
        for epoch in range(1, config.max_epochs + 1):
            if not timer.next_epoch_fits():
                stopped_for_time = True
                break
            # Validation scoring at the end of each epoch leaves the model in eval mode.
            model.train()
            order = torch.randperm(n_legitimate, generator=shuffle)
            loss_total = 0.0
            for start in range(0, n_legitimate, config.batch_size):
                if timer.out_of_time():
                    stopped_for_time = True
                    break
                rows = batch_features[order[start : start + config.batch_size]]
                optimizer.zero_grad()
                reconstruction = model(rows)
                _check_reconstruction(reconstruction, rows)
                loss = loss_function(reconstruction, rows)
                # A diverged batch must not reach the weights: a finite loss can still overflow in
                # its gradients, so check both, and the weights after the step.
                if not torch.isfinite(loss):
                    raise ValueError(f"reconstruction loss is not finite at epoch {epoch}")
                loss.backward()
                if not _all_finite(p.grad for p in model.parameters() if p.grad is not None):
                    raise ValueError(f"gradients are not finite at epoch {epoch}")
                optimizer.step()
                if not _all_finite(model.parameters()):
                    raise ValueError(f"weights are not finite at epoch {epoch}")
                # AdamW keeps a running average of each squared gradient, and a large enough
                # gradient overflows it to inf in float32. The gradient part of that weight's update
                # is then 0 for the rest of the run while every other check still passes, so check
                # the optimizer's state too.
                if not _all_finite(_optimizer_tensors(optimizer)):
                    raise ValueError(f"optimizer state is not finite at epoch {epoch}")
                loss_total += loss.item() * rows.shape[0]
            if stopped_for_time:
                break

            validation_ap = average_precision(
                validation_y, predict_anomaly_scores(model, validation_x)
            )
            history.append(EpochResult(epoch, loss_total / n_legitimate, validation_ap))
            timer.end_epoch()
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
    return PretrainingResult(
        model=model,
        best_epoch=best_epoch,
        best_validation_average_precision=best_average_precision,
        history=tuple(history),
        stopped_early=not stopped_for_time and len(history) < config.max_epochs,
        legitimate_rows=n_legitimate,
        excluded_fraud_rows=train_x.shape[0] - n_legitimate,
        stopped_for_time=stopped_for_time,
    )


class EncoderClassifier(nn.Module):
    """A pretrained encoder with a one-logit head: higher means more likely fraud."""

    def __init__(self, encoder: nn.Module, n_features: int, dropout: float) -> None:
        super().__init__()
        self.n_features = n_features
        self.encoder = encoder
        self.head = nn.Sequential(nn.ReLU(), nn.Dropout(dropout), nn.Linear(CODE_WIDTH, 1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        _check_input(features, self.n_features)
        return self.head(self.encoder(features)).squeeze(-1)


def build_encoder_classifier(
    pretrained: PretrainingResult, *, dropout: float, seed: int
) -> EncoderClassifier:
    """Build a classifier from a copy of the pretrained encoder, ready to fine-tune.

    The copy shares no tensor with the autoencoder, so fine-tuning never changes its anomaly scores.
    Every dropout layer gets the classifier's dropout, the head's initial weights are fixed by seed,
    and the caller's global PyTorch random state is left as it was. Fine-tune every layer with
    `training.train_model`.
    """
    if not isinstance(pretrained, PretrainingResult):
        raise TypeError(
            "build_encoder_classifier needs the PretrainingResult of pretrain_autoencoder, "
            f"got {type(pretrained).__name__}"
        )
    _check_dropout(dropout)
    encoder = copy.deepcopy(pretrained.model.encoder)
    for layer in encoder.modules():
        if isinstance(layer, nn.Dropout):
            layer.p = dropout
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        classifier = EncoderClassifier(encoder, pretrained.model.n_features, dropout)
    return classifier.train()
