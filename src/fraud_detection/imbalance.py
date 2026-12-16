"""Treatments for rare fraud labels, kept separate as decision #8 compares them.

- "standard": plain binary cross-entropy (BCE) on logits.
- "weighted": BCE with each fraud row weighted by legitimate / fraud rows in the training labels.
- "focal": focal loss, which shrinks the loss of rows the model already gets right.
- "oversample": plain BCE on the training rows plus random copies of training fraud rows.

Validation and test rows are never resampled or used for weights: they keep the natural fraud rate.
"""

import math
from typing import Literal, get_args

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import ArrayLike
from torch import nn

ImbalanceOption = Literal["standard", "weighted", "focal", "oversample"]
IMBALANCE_OPTIONS: tuple[ImbalanceOption, ...] = get_args(ImbalanceOption)


class FocalLoss(nn.Module):
    """Mean focal loss on logits: BCE times (1 - p_t) ** gamma, with no class weight (alpha).

    p_t is the predicted probability of the true class, so confident correct rows lose most of
    their loss. Gamma 0 gives plain BCE.
    """

    def __init__(self, gamma: float = 2.0) -> None:
        super().__init__()
        if not gamma >= 0:
            raise ValueError(f"gamma must be 0 or more, got {gamma}")
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        # exp(-bce) is p_t, so 1 - p_t is -expm1(-bce), which stays precise for confident rows.
        # The clamp keeps a fractional gamma from giving a NaN gradient where bce is exactly 0.
        modulator = (-torch.expm1(-bce)).clamp_min(torch.finfo(bce.dtype).tiny)
        return (bce * modulator**self.gamma).mean()


def _check_labels(labels: np.ndarray) -> None:
    if labels.ndim != 1:
        raise ValueError(f"labels must be 1-D, got shape {labels.shape}")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("labels must be 0 or 1")


def positive_class_weight(labels: ArrayLike) -> float:
    """Return legitimate rows / fraud rows, the weight for fraud rows in weighted BCE."""
    y = np.asarray(labels)
    _check_labels(y)
    fraud = int(np.count_nonzero(y == 1))
    legitimate = y.size - fraud
    if fraud == 0 or legitimate == 0:
        raise ValueError("labels need both fraud and legitimate rows")
    return legitimate / fraud


def oversample_minority(
    features: ArrayLike, labels: ArrayLike, *, ratio: float = 1.0, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the training rows plus random copies of fraud rows. Use on training data only.

    Every original row stays, in its order. Copies of fraud rows, drawn with replacement, are
    appended until there are at least ratio * legitimate fraud rows; ratio 1.0 means equal counts.
    The same seed gives the same copies. The inputs are not modified.
    """
    x = np.asarray(features)
    y = np.asarray(labels)
    if not 0 < ratio <= 1:
        raise ValueError(f"ratio must be above 0 and at most 1, got {ratio}")
    _check_labels(y)
    if x.ndim == 0 or x.shape[0] != y.size:
        raise ValueError(
            f"features and labels need the same number of rows, got {x.shape} and {y.shape}"
        )
    fraud_rows = np.flatnonzero(y == 1)
    if fraud_rows.size == 0:
        raise ValueError("labels need at least one fraud row to oversample")
    legitimate = y.size - fraud_rows.size
    # Rounding first stops float noise from adding a row, as in 0.1 * 30 = 3.0000000000000004.
    target = math.ceil(round(ratio * legitimate, 9))
    copies = np.random.default_rng(seed).choice(fraud_rows, size=max(0, target - fraud_rows.size))
    rows = np.concatenate((np.arange(y.size), copies))
    return x[rows], y[rows]


def make_loss(
    option: ImbalanceOption, train_labels: ArrayLike, *, focal_gamma: float = 2.0
) -> nn.Module:
    """Return the loss for an imbalance option; weighted BCE takes its weight from train_labels."""
    if option in ("standard", "oversample"):
        return nn.BCEWithLogitsLoss()
    if option == "weighted":
        weight = positive_class_weight(train_labels)
        return nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, dtype=torch.float32))
    if option == "focal":
        return FocalLoss(focal_gamma)
    raise ValueError(f"unknown imbalance option {option!r}; expected one of {IMBALANCE_OPTIONS}")
