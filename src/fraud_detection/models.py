"""Supervised fraud classifiers: an MLP, a residual MLP and a tabular Transformer.

Each network maps a float tensor of shape (batch, n_features) to one logit per row, shape (batch,).
A higher logit means more likely fraud; torch.sigmoid turns a logit into a probability.
"""

import math
from typing import Literal, get_args

import torch
from torch import nn

ModelName = Literal["mlp", "residual_mlp", "transformer"]
MODEL_NAMES: tuple[ModelName, ...] = get_args(ModelName)

# Decision #8 approves dropout from 0 to 0.4.
MAX_DROPOUT = 0.4

_MLP_WIDTHS = (128, 64)
_RESIDUAL_WIDTH = 128
_RESIDUAL_INNER_WIDTH = 256
_RESIDUAL_BLOCKS = 2
_TOKEN_WIDTH = 32
_TRANSFORMER_LAYERS = 2
_TRANSFORMER_HEADS = 4
_TRANSFORMER_FEEDFORWARD_WIDTH = 64


def _check_input(features: torch.Tensor, n_features: int) -> None:
    if features.ndim != 2 or features.shape[1] != n_features:
        raise ValueError(
            f"expected input of shape (batch, {n_features}), got {tuple(features.shape)}"
        )


class MLP(nn.Module):
    """Two hidden layers of 128 and 64 units with ReLU and dropout."""

    def __init__(self, n_features: int, dropout: float) -> None:
        super().__init__()
        self.n_features = n_features
        first, second = _MLP_WIDTHS
        self.layers = nn.Sequential(
            nn.Linear(n_features, first),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(first, second),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(second, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        _check_input(features, self.n_features)
        return self.layers(features).squeeze(-1)


class _ResidualBlock(nn.Module):
    """x + f(x), where f normalizes x first (pre-LayerNorm) and widens it in between."""

    def __init__(self, width: int, inner_width: int, dropout: float) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, inner_width),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(inner_width, width),
            nn.Dropout(dropout),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden + self.body(hidden)


class ResidualMLP(nn.Module):
    """A 128-wide MLP with two residual blocks of inner width 256."""

    def __init__(self, n_features: int, dropout: float) -> None:
        super().__init__()
        self.n_features = n_features
        self.input = nn.Linear(n_features, _RESIDUAL_WIDTH)
        self.blocks = nn.Sequential(
            *(
                _ResidualBlock(_RESIDUAL_WIDTH, _RESIDUAL_INNER_WIDTH, dropout)
                for _ in range(_RESIDUAL_BLOCKS)
            )
        )
        self.head = nn.Sequential(
            nn.LayerNorm(_RESIDUAL_WIDTH), nn.ReLU(), nn.Linear(_RESIDUAL_WIDTH, 1)
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        _check_input(features, self.n_features)
        return self.head(self.blocks(self.input(features))).squeeze(-1)


class TabularTransformer(nn.Module):
    """A feature-tokenizer Transformer for numeric columns.

    Each feature x_j becomes the token x_j * weight_j + bias_j. A learned [CLS] token goes first,
    a Transformer encoder mixes the tokens with attention, and a small head turns the [CLS]
    token into the logit.
    """

    def __init__(self, n_features: int, dropout: float) -> None:
        super().__init__()
        self.n_features = n_features
        bound = 1 / math.sqrt(_TOKEN_WIDTH)
        self.weight = nn.Parameter(torch.empty(n_features, _TOKEN_WIDTH).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(n_features, _TOKEN_WIDTH).uniform_(-bound, bound))
        self.cls_token = nn.Parameter(torch.empty(1, 1, _TOKEN_WIDTH).uniform_(-bound, bound))
        layer = nn.TransformerEncoderLayer(
            d_model=_TOKEN_WIDTH,
            nhead=_TRANSFORMER_HEADS,
            dim_feedforward=_TRANSFORMER_FEEDFORWARD_WIDTH,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=_TRANSFORMER_LAYERS, enable_nested_tensor=False
        )
        self.head = nn.Sequential(nn.LayerNorm(_TOKEN_WIDTH), nn.ReLU(), nn.Linear(_TOKEN_WIDTH, 1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        _check_input(features, self.n_features)
        tokens = features.unsqueeze(-1) * self.weight + self.bias
        cls_tokens = self.cls_token.expand(features.shape[0], -1, -1)
        encoded = self.encoder(torch.cat((cls_tokens, tokens), dim=1))
        return self.head(encoded[:, 0]).squeeze(-1)


_MODELS: dict[ModelName, type[nn.Module]] = {
    "mlp": MLP,
    "residual_mlp": ResidualMLP,
    "transformer": TabularTransformer,
}


def build_model(name: ModelName, n_features: int, *, dropout: float, seed: int) -> nn.Module:
    """Build the named network with initial weights fixed by seed.

    The caller's global PyTorch random state is left as it was.
    """
    if name not in _MODELS:
        raise ValueError(f"unknown model {name!r}; expected one of {MODEL_NAMES}")
    if n_features < 1:
        raise ValueError(f"n_features must be 1 or more, got {n_features}")
    if not 0.0 <= dropout <= MAX_DROPOUT:
        raise ValueError(f"dropout must be from 0 to {MAX_DROPOUT}, got {dropout}")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return _MODELS[name](n_features, dropout)
