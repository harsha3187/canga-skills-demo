import copy
import math

import numpy as np
import pytest
import torch
from torch import nn

from fraud_detection import training
from fraud_detection.imbalance import IMBALANCE_OPTIONS, make_loss, positive_class_weight
from fraud_detection.metrics import average_precision
from fraud_detection.models import MODEL_NAMES, build_model
from fraud_detection.synthetic import LABEL_COLUMN, make_transactions
from fraud_detection.training import (
    PATIENCE,
    TrainingConfig,
    predict_logits,
    predict_scores,
    train_model,
)

N_FEATURES = 29


def _split(n_rows: int, fraud_count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic V1..V28 and log1p(Amount) as float32 arrays; a test stand-in for #21's features."""
    rows = make_transactions(n_rows, fraud_count=fraud_count, seed=seed)
    features = [[row[f"V{i}"] for i in range(1, 29)] + [math.log1p(row["Amount"])] for row in rows]
    labels = [row[LABEL_COLUMN] for row in rows]
    return np.array(features, dtype=np.float32), np.array(labels, dtype=np.float32)


class _Recorder(nn.Module):
    """Wraps a network and records the mode and the input rows of every forward call."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner
        self.n_features = inner.n_features
        self.calls: list[tuple[bool, torch.Tensor]] = []
        self.first_training_random_state: torch.Tensor | None = None

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if self.training and self.first_training_random_state is None:
            self.first_training_random_state = torch.random.get_rng_state()
        self.calls.append((self.training, features.detach().clone()))
        return self.inner(features)

    def epochs(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Return (training rows, validation rows) per epoch; each epoch ends with validation."""
        epochs, training_batches, validation_batches = [], [], []
        for index, (is_training, rows) in enumerate(self.calls):
            (training_batches if is_training else validation_batches).append(rows)
            next_is_training = index + 1 < len(self.calls) and self.calls[index + 1][0]
            if not is_training and (next_is_training or index + 1 == len(self.calls)):
                epochs.append((torch.cat(training_batches), torch.cat(validation_batches)))
                training_batches, validation_batches = [], []
        return epochs


class _LogitIsFirstColumn(nn.Module):
    """Returns the first column as the logit; the parameter gives AdamW something to step."""

    n_features = 1

    def __init__(self) -> None:
        super().__init__()
        self.unused = nn.Parameter(torch.zeros(1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features[:, 0] + 0 * self.unused


def _same_weights(first: dict[str, torch.Tensor], second: dict[str, torch.Tensor]) -> bool:
    return first.keys() == second.keys() and all(torch.equal(first[k], second[k]) for k in first)


@pytest.mark.parametrize("name", MODEL_NAMES)
@pytest.mark.parametrize(("dropout", "batch_size"), [(0.0, 32), (0.3, 1000)])
def test_same_weights_and_seed_give_the_same_run_whatever_the_global_random_state(
    name, dropout, batch_size
):
    train_x, train_y = _split(200, 20, seed=1)
    validation_x, validation_y = _split(100, 10, seed=2)
    start = build_model(name, N_FEATURES, dropout=dropout, seed=0)
    config = TrainingConfig(seed=3, batch_size=batch_size, max_epochs=2)

    torch.manual_seed(111)
    first = train_model(copy.deepcopy(start), config, train_x, train_y, validation_x, validation_y)
    torch.manual_seed(12345)
    torch.rand(100)
    second = train_model(copy.deepcopy(start), config, train_x, train_y, validation_x, validation_y)

    assert first.history == second.history
    assert _same_weights(first.model.state_dict(), second.model.state_dict())


def test_the_trainer_seed_sets_the_shuffle():
    train_x, train_y = _split(200, 20, seed=1)
    validation_x, validation_y = _split(100, 10, seed=2)
    start = build_model("mlp", N_FEATURES, dropout=0.0, seed=0)

    runs = [
        train_model(
            copy.deepcopy(start),
            TrainingConfig(seed=seed, batch_size=32, max_epochs=1),
            train_x,
            train_y,
            validation_x,
            validation_y,
        )
        for seed in (3, 4)
    ]

    assert not _same_weights(runs[0].model.state_dict(), runs[1].model.state_dict())


def test_dropout_draws_from_a_generator_set_by_the_trainer_seed():
    # A new seed also changes the shuffle, so check the generator dropout reads, not the weights.
    train_x, train_y = _split(100, 10, seed=1)
    validation_x, validation_y = _split(50, 5, seed=2)
    states = {}
    for seed in (3, 4):
        model = _Recorder(build_model("mlp", N_FEATURES, dropout=0.3, seed=0))
        train_model(
            model,
            TrainingConfig(seed=seed, max_epochs=1),
            train_x,
            train_y,
            validation_x,
            validation_y,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            expected = torch.random.get_rng_state()
        assert torch.equal(model.first_training_random_state, expected)
        states[seed] = model.first_training_random_state

    assert not torch.equal(states[3], states[4])


def test_training_leaves_the_global_random_state_alone():
    train_x, train_y = _split(100, 10, seed=1)
    validation_x, validation_y = _split(50, 5, seed=2)
    model = build_model("mlp", N_FEATURES, dropout=0.3, seed=0)
    before = torch.random.get_rng_state()

    train_model(model, TrainingConfig(max_epochs=2), train_x, train_y, validation_x, validation_y)

    assert torch.equal(torch.random.get_rng_state(), before)


def test_every_epoch_trains_in_training_mode_and_validates_in_eval_mode():
    train_x, train_y = _split(200, 20, seed=1)
    validation_x, validation_y = _split(100, 10, seed=2)
    model = _Recorder(build_model("mlp", N_FEATURES, dropout=0.3, seed=0))

    result = train_model(
        model,
        TrainingConfig(batch_size=64, max_epochs=3),
        train_x,
        train_y,
        validation_x,
        validation_y,
    )

    # 200 rows in batches of 64 are 4 training steps; 100 validation rows are one eval pass.
    assert [is_training for is_training, _ in model.calls] == ([True] * 4 + [False]) * 3
    assert not result.model.training


def test_returns_the_best_epoch_weights_and_stops_after_five_epochs_without_improvement(
    monkeypatch,
):
    train_x, train_y = _split(60, 10, seed=1)
    validation_x, validation_y = _split(40, 5, seed=2)
    model = build_model("mlp", N_FEATURES, dropout=0.0, seed=0)
    scripted = [0.50, 0.60, 0.60, 0.55, 0.70, 0.65, 0.70, 0.60, 0.60, 0.60, 0.90]
    script = iter(scripted)
    weights_at_scoring = []

    def scripted_average_precision(labels, scores):
        weights_at_scoring.append(copy.deepcopy(model.state_dict()))
        return next(script)

    monkeypatch.setattr(training, "average_precision", scripted_average_precision)

    result = train_model(
        model, TrainingConfig(batch_size=16), train_x, train_y, validation_x, validation_y
    )

    # Epochs 1, 2 and 5 improve; ties (epochs 3 and 7) do not; epochs 6 to 10 do not, so training
    # stops after epoch 10 and never sees the 0.90.
    assert PATIENCE == 5
    assert [epoch.validation_average_precision for epoch in result.history] == scripted[:10]
    assert result.best_epoch == 5
    assert result.best_validation_average_precision == 0.70
    assert result.stopped_early
    assert not _same_weights(weights_at_scoring[4], weights_at_scoring[9])
    assert _same_weights(result.model.state_dict(), weights_at_scoring[4])


def test_a_run_that_keeps_improving_trains_every_epoch(monkeypatch):
    train_x, train_y = _split(60, 10, seed=1)
    validation_x, validation_y = _split(40, 5, seed=2)
    script = iter([0.1, 0.2, 0.3])
    monkeypatch.setattr(training, "average_precision", lambda labels, scores: next(script))

    result = train_model(
        build_model("mlp", N_FEATURES, dropout=0.0, seed=0),
        TrainingConfig(max_epochs=3),
        train_x,
        train_y,
        validation_x,
        validation_y,
    )

    assert len(result.history) == 3
    assert result.best_epoch == 3
    assert not result.stopped_early


def test_early_stopping_ranks_logits_not_saturated_probabilities():
    model = _LogitIsFirstColumn()
    validation_x = np.array([[100.0], [90.0]], dtype=np.float32)
    validation_y = np.array([1, 0])
    scores = predict_scores(model, validation_x)
    assert scores[0] == scores[1] == 1.0
    assert average_precision(validation_y, scores) == 0.5

    result = train_model(
        model,
        TrainingConfig(max_epochs=2),
        np.array([[1.0], [-1.0]]),
        np.array([1, 0]),
        validation_x,
        validation_y,
    )

    assert [epoch.validation_average_precision for epoch in result.history] == [1.0, 1.0]


@pytest.mark.parametrize("option", IMBALANCE_OPTIONS)
def test_validation_rows_never_reach_training(option, monkeypatch):
    train_x, train_y = _split(300, 25, seed=1)
    small_x, small_y = _split(60, 6, seed=2)
    large_x, large_y = _split(90, 30, seed=3)
    # Validation splits differ in size, fraud rate and features: +100 rows can't hide in training.
    splits = [(small_x, small_y), (large_x + 100.0, large_y)]
    assert len({positive_class_weight(y) for y in (train_y, small_y, large_y)}) == 3
    loss_calls, ap_calls = [], []

    def recording_make_loss(option_, labels, **kwargs):
        loss = make_loss(option_, labels, **kwargs)
        loss_calls.append((np.array(labels, copy=True), loss))
        return loss

    def recording_average_precision(labels, scores):
        ap_calls.append((np.array(labels, copy=True), len(scores)))
        return average_precision(labels, scores)

    monkeypatch.setattr(training, "make_loss", recording_make_loss)
    monkeypatch.setattr(training, "average_precision", recording_average_precision)
    start = build_model("mlp", N_FEATURES, dropout=0.2, seed=0)
    config = TrainingConfig(imbalance=option, seed=7, batch_size=64, max_epochs=3)
    training_rows = {row.tobytes() for row in train_x}
    train_losses = []

    for validation_x, validation_y in splits:
        originals = (validation_x.copy(), validation_y.copy())
        loss_calls.clear()
        ap_calls.clear()
        model = _Recorder(copy.deepcopy(start))

        result = train_model(model, config, train_x, train_y, validation_x, validation_y)

        train_losses.append([epoch.train_loss for epoch in result.history])
        [(loss_labels, loss)] = loss_calls
        np.testing.assert_array_equal(loss_labels, train_y)
        if option == "weighted":
            assert loss.pos_weight.item() == positive_class_weight(train_y) == 11.0
        assert len(ap_calls) == 3
        for ap_labels, n_scores in ap_calls:
            np.testing.assert_array_equal(ap_labels, validation_y)
            assert n_scores == validation_y.size
        epochs = model.epochs()
        assert len(epochs) == 3
        for rows_trained, rows_scored in epochs:
            assert all(row.numpy().tobytes() in training_rows for row in rows_trained)
            if option == "oversample":
                assert rows_trained.shape[0] > train_x.shape[0]
            else:
                assert rows_trained.shape[0] == train_x.shape[0]
            assert torch.equal(rows_scored, torch.from_numpy(validation_x))
        np.testing.assert_array_equal(validation_x, originals[0])
        np.testing.assert_array_equal(validation_y, originals[1])

    assert train_losses[0] == train_losses[1]


def test_predictions_are_batched_and_handle_no_rows():
    model = build_model("mlp", N_FEATURES, dropout=0.3, seed=0)
    features, _ = _split(10, 1, seed=1)

    logits = predict_logits(model, features)

    assert logits.dtype == np.float64
    np.testing.assert_array_equal(predict_logits(model, features, batch_size=3), logits)
    np.testing.assert_allclose(predict_scores(model, features), 1 / (1 + np.exp(-logits)))
    assert predict_logits(model, np.empty((0, N_FEATURES))).shape == (0,)
    with pytest.raises(ValueError, match="batch_size"):
        predict_logits(model, features, batch_size=0)


def _invalid_inputs():
    train_x, train_y = _split(40, 4, seed=1)
    validation_x, validation_y = _split(20, 2, seed=2)
    nan_x = train_x.copy()
    nan_x[0, 0] = math.nan
    bad_y = train_y.copy()
    bad_y[0] = 2
    return [
        ((train_x, train_y, validation_x, np.zeros_like(validation_y)), "both fraud"),
        ((train_x, train_y, validation_x[:, :28], validation_y), "same columns"),
        ((nan_x, train_y, validation_x, validation_y), "finite"),
        ((train_x, bad_y, validation_x, validation_y), "0 or 1"),
        ((train_x, train_y[:-1], validation_x, validation_y), "one label per row"),
    ]


@pytest.mark.parametrize(("data", "message"), _invalid_inputs())
def test_invalid_data_is_rejected(data, message):
    model = build_model("mlp", N_FEATURES, dropout=0.0, seed=0)

    with pytest.raises(ValueError, match=message):
        train_model(model, TrainingConfig(max_epochs=1), *data)


def test_data_with_a_different_width_from_the_model_is_rejected():
    train_x, train_y = _split(40, 4, seed=1)
    validation_x, validation_y = _split(20, 2, seed=2)
    model = build_model("mlp", 31, dropout=0.0, seed=0)

    with pytest.raises(ValueError, match="model expects 31 features"):
        train_model(model, TrainingConfig(), train_x, train_y, validation_x, validation_y)


@pytest.mark.parametrize(
    ("setting", "message"),
    [
        ({"learning_rate": 0.01}, "learning_rate"),
        ({"learning_rate": 0.00005}, "learning_rate"),
        ({"max_epochs": 51}, "max_epochs"),
        ({"max_epochs": 0}, "max_epochs"),
        ({"batch_size": 0}, "batch_size"),
        ({"imbalance": "smote"}, "unknown imbalance option"),
        ({"oversample_ratio": 0.0}, "oversample_ratio"),
        ({"focal_gamma": -1.0}, "focal_gamma"),
        ({"weight_decay": -0.1}, "weight_decay"),
    ],
)
def test_settings_outside_the_approved_ranges_are_rejected(setting, message):
    with pytest.raises(ValueError, match=message):
        TrainingConfig(**setting)
