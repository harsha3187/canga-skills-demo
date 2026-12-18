import copy
import math

import numpy as np
import pytest
import torch
from torch import nn

from fraud_detection import training
from fraud_detection.evaluation import LARGEST_SCORE
from fraud_detection.imbalance import (
    IMBALANCE_OPTIONS,
    make_loss,
    oversample_minority,
    positive_class_weight,
)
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


class _GoesBad(nn.Module):
    """Wraps a network; from epoch `from_epoch` on, one kind of value stops being finite.

    - "weights": the network's first weight turns NaN before a training batch, as in a blow-up.
    - "loss": training logits rise by 1e38, so the mean loss overflows float32 to inf while its
      gradients, the weights and the validation logits stay finite.
    - "optimizer state": the gradient reaching each training logit becomes 1e30, so the squared
      gradients overflow AdamW's running average while the loss, the weights and the validation
      logits stay finite. Scaling the rows would not do it here: once the network ranks every
      training row correctly, its scaled logits saturate the loss and give no gradient at all.
    - "validation logits": validation logits are NaN; training stays finite.
    - "unused weight": a weight the forward never reads turns NaN during training.
    - "unused weight while scoring": that weight turns NaN during the validation pass instead.

    Like some models, it refuses to score with weights that are not finite.
    """

    KINDS = (
        "weights",
        "loss",
        "optimizer state",
        "validation logits",
        "unused weight",
        "unused weight while scoring",
    )

    def __init__(self, inner: nn.Module, kind: str, from_epoch: int) -> None:
        super().__init__()
        self.inner, self.n_features = inner, inner.n_features
        self.kind, self.from_epoch, self.epoch = kind, from_epoch, 1
        # No gradient ever reaches it, so AdamW leaves it alone.
        self.unused = nn.Parameter(torch.zeros(1))
        self.bad_batch_reached_backward = False

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if not self.training and not _all_finite(self):
            raise RuntimeError("cannot score with weights that are not finite")
        bad = self.epoch >= self.from_epoch
        turns_bad = {"weights": True, "unused weight": True, "unused weight while scoring": False}
        if bad and turns_bad.get(self.kind) == self.training:
            weight = next(self.inner.parameters()) if self.kind == "weights" else self.unused
            with torch.no_grad():
                weight.fill_(math.nan)
        logits = self.inner(features)
        if self.training and bad and self.kind == "loss":
            logits = logits + 1e38
            logits.register_hook(self._reached_backward)
        if self.training and bad and self.kind == "optimizer state":
            logits.register_hook(lambda gradient: torch.full_like(gradient, 1e30))
        if not self.training:
            if bad and self.kind == "validation logits":
                logits = logits * math.nan
            # Each epoch ends with one validation pass.
            self.epoch += 1
        return logits

    def _reached_backward(self, gradient: torch.Tensor) -> None:
        self.bad_batch_reached_backward = True


def _all_finite(model: nn.Module) -> bool:
    return all(torch.isfinite(p).all() for p in model.parameters())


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
    assert not result.diverged


def test_a_time_budget_stops_before_an_epoch_that_would_overrun_and_keeps_the_best_weights(
    monkeypatch,
):
    train_x, train_y = _split(60, 10, seed=1)
    validation_x, validation_y = _split(40, 5, seed=2)
    model = build_model("mlp", N_FEATURES, dropout=0.0, seed=0)
    clock = _Clock()
    script = iter([(0.6, 100.0), (0.5, 150.0), (0.9, 0.0)])
    weights_at_scoring = []

    def scripted_average_precision(labels, scores):
        weights_at_scoring.append(copy.deepcopy(model.state_dict()))
        average_precision, seconds = next(script)
        clock.now += seconds
        return average_precision

    monkeypatch.setattr(training, "average_precision", scripted_average_precision)

    # Epoch 1 takes 100 s and epoch 2 150 s. Epoch 3 would start at 250 s and, as slow as epoch 2,
    # end at 400 s, past the 380 s budget, so it never starts.
    result = train_model(
        model,
        TrainingConfig(batch_size=16),
        train_x,
        train_y,
        validation_x,
        validation_y,
        time_budget_seconds=380.0,
        clock=clock,
    )

    assert len(result.history) == 2
    assert result.stopped_for_time
    assert not result.stopped_early
    assert result.best_epoch == 1
    assert _same_weights(result.model.state_dict(), weights_at_scoring[0])


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class _SlowBatches(nn.Module):
    """Advances a fake clock on each training batch: `seconds[epoch - 1]` per batch."""

    def __init__(self, inner: nn.Module, clock: _Clock, seconds: list[float]) -> None:
        super().__init__()
        self.inner, self.n_features = inner, inner.n_features
        self.clock, self.seconds, self.epoch = clock, seconds, 0

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if self.training:
            self.clock.now += self.seconds[self.epoch]
        return self.inner(features)


def test_a_time_budget_drops_an_unfinished_epoch_and_refuses_when_no_epoch_finished(monkeypatch):
    train_x, train_y = _split(64, 10, seed=1)
    validation_x, validation_y = _split(40, 5, seed=2)
    clock = _Clock()
    model = _SlowBatches(build_model("mlp", N_FEATURES, dropout=0.0, seed=0), clock, [10.0, 30.0])
    weights_at_scoring = []

    def recording_average_precision(labels, scores):
        weights_at_scoring.append(copy.deepcopy(model.state_dict()))
        model.epoch += 1
        return 0.5

    monkeypatch.setattr(training, "average_precision", recording_average_precision)
    # Four batches an epoch: epoch 1 ends at 40 s; epoch 2 starts, as 40 + 40 <= 100, but its
    # batches take 30 s, so the budget passes after its third batch and that epoch is dropped.
    config = TrainingConfig(batch_size=16)
    args = (train_x, train_y, validation_x, validation_y)
    result = train_model(model, config, *args, time_budget_seconds=100.0, clock=clock)

    assert len(result.history) == 1
    assert result.stopped_for_time
    assert clock.now == 130.0
    assert _same_weights(result.model.state_dict(), weights_at_scoring[0])

    clock.now, model.epoch = 0.0, 0
    with pytest.raises(training.TimeBudgetExhausted, match="before the first epoch finished"):
        train_model(model, config, *args, time_budget_seconds=15.0, clock=clock)


@pytest.mark.parametrize("kind", _GoesBad.KINDS)
def test_a_diverged_run_stops_and_keeps_its_best_finite_epoch(kind, monkeypatch):
    train_x, train_y = _split(60, 10, seed=1)
    validation_x, validation_y = _split(40, 5, seed=2)
    model = _GoesBad(build_model("mlp", N_FEATURES, dropout=0.0, seed=0), kind, from_epoch=3)
    script = iter([0.6, 0.5, 0.9, 0.9])
    weights_at_scoring = []

    def finite_average_precision(labels, scores):
        assert np.isfinite(scores).all()
        weights_at_scoring.append(copy.deepcopy(model.state_dict()))
        return next(script)

    monkeypatch.setattr(training, "average_precision", finite_average_precision)

    # Epoch 1 is the best so far, and epoch 3 goes bad, so the run ends and drops epoch 3.
    config = TrainingConfig(batch_size=16, max_epochs=10)
    result = train_model(model, config, train_x, train_y, validation_x, validation_y)

    assert result.diverged
    assert not result.stopped_early
    assert not result.stopped_for_time
    assert [epoch.epoch for epoch in result.history] == [1, 2]
    assert result.best_epoch == 1
    assert result.best_validation_average_precision == 0.6
    assert _same_weights(result.model.state_dict(), weights_at_scoring[0])
    assert _all_finite(result.model)
    assert all(parameter.grad is None for parameter in result.model.parameters())
    assert not result.model.training
    assert not model.bad_batch_reached_backward


@pytest.mark.parametrize("kind", _GoesBad.KINDS)
def test_a_run_that_diverges_in_its_first_epoch_has_no_best_epoch(kind):
    train_x, train_y = _split(60, 10, seed=1)
    validation_x, validation_y = _split(40, 5, seed=2)
    model = _GoesBad(build_model("mlp", N_FEATURES, dropout=0.0, seed=0), kind, from_epoch=1)

    with pytest.raises(training.TrainingDiverged, match="no best epoch"):
        train_model(
            model, TrainingConfig(batch_size=16), train_x, train_y, validation_x, validation_y
        )


def test_a_run_whose_adamw_squared_gradients_overflow_has_diverged():
    # The loss, the weights and the validation logits all stay finite, but gradients this large
    # overflow AdamW's running average of squared gradients, and their updates would silently stop.
    train_x, train_y = _split(60, 10, seed=1)
    validation_x, validation_y = _split(40, 5, seed=2)
    data = (train_x * 1e24, train_y, validation_x * 1e24, validation_y)
    model = _Recorder(build_model("mlp", N_FEATURES, dropout=0.0, seed=0))

    with pytest.raises(training.TrainingDiverged, match="the optimizer state stopped being finite"):
        train_model(model, TrainingConfig(batch_size=16), *data)

    # It stops right after the step that overflowed, not at the end of the epoch.
    assert [is_training for is_training, _ in model.calls] == [True]


class _LastStateGoesBad(torch.optim.AdamW):
    """AdamW whose last parameter's running average of gradients turns inf at step `bad_step`."""

    bad_step = 8

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.steps = 0

    def step(self, closure=None):
        loss = super().step(closure)
        self.steps += 1
        if self.steps == self.bad_step:
            self.state[self.param_groups[-1]["params"][-1]]["exp_avg"].fill_(math.inf)
        return loss


def test_any_optimizer_state_tensor_after_any_step_counts(monkeypatch):
    # Four batches an epoch, so step 8 is the last of epoch 2, and only one tensor goes bad: the
    # epoch is dropped even though no batch follows the bad step and the squared averages are fine.
    train_x, train_y = _split(64, 10, seed=1)
    validation_x, validation_y = _split(40, 5, seed=2)
    monkeypatch.setattr(torch.optim, "AdamW", _LastStateGoesBad)

    result = train_model(
        build_model("mlp", N_FEATURES, dropout=0.0, seed=0),
        TrainingConfig(batch_size=16, max_epochs=2),
        train_x,
        train_y,
        validation_x,
        validation_y,
    )

    assert result.diverged
    assert [epoch.epoch for epoch in result.history] == [1]
    assert result.best_epoch == 1


@pytest.mark.parametrize(("kind", "diverged"), [("loss", True), ("unused weight", False)])
def test_the_time_budget_or_divergence_whichever_comes_first_ends_the_run(
    kind, diverged, monkeypatch
):
    train_x, train_y = _split(64, 10, seed=1)
    validation_x, validation_y = _split(40, 5, seed=2)
    clock = _Clock()
    goes_bad = _GoesBad(build_model("mlp", N_FEATURES, dropout=0.0, seed=0), kind, from_epoch=2)
    model = _SlowBatches(goes_bad, clock, [10.0, 30.0])
    weights_at_scoring = []

    def recording_average_precision(labels, scores):
        weights_at_scoring.append(copy.deepcopy(model.state_dict()))
        model.epoch += 1
        return 0.5

    monkeypatch.setattr(training, "average_precision", recording_average_precision)
    # As in the test above, the budget passes during epoch 2. Its first batch's loss overflows
    # before then; a NaN weight is only checked after the epoch, which the budget ends first.
    result = train_model(
        model,
        TrainingConfig(batch_size=16),
        train_x,
        train_y,
        validation_x,
        validation_y,
        time_budget_seconds=100.0,
        clock=clock,
    )

    assert result.diverged is diverged
    assert result.stopped_for_time is not diverged
    assert len(result.history) == 1
    assert _same_weights(result.model.state_dict(), weights_at_scoring[0])


@pytest.mark.parametrize("budget", [0, -1.0, math.nan, math.inf, True, "60"])
def test_a_time_budget_must_be_a_positive_finite_number(budget):
    train_x, train_y = _split(60, 10, seed=1)
    with pytest.raises(ValueError, match="time_budget_seconds"):
        train_model(
            build_model("mlp", N_FEATURES, dropout=0.0, seed=0),
            TrainingConfig(max_epochs=1),
            train_x,
            train_y,
            train_x,
            train_y,
            time_budget_seconds=budget,
        )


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
    loss_calls, ap_calls, batch_labels = [], [], []

    def recording_make_loss(option_, labels, **kwargs):
        loss = make_loss(option_, labels, **kwargs)
        loss_calls.append((np.array(labels, copy=True), loss))

        def recording_loss(logits, labels_):
            batch_labels.append(labels_.clone())
            return loss(logits, labels_)

        return recording_loss

    def recording_average_precision(labels, scores):
        ap_calls.append((np.array(labels, copy=True), len(scores)))
        return average_precision(labels, scores)

    monkeypatch.setattr(training, "make_loss", recording_make_loss)
    monkeypatch.setattr(training, "average_precision", recording_average_precision)
    start = build_model("mlp", N_FEATURES, dropout=0.2, seed=0)
    config = TrainingConfig(imbalance=option, seed=7, batch_size=64, max_epochs=3)
    training_pairs = {
        (row.tobytes(), float(label)) for row, label in zip(train_x, train_y, strict=True)
    }
    train_losses = []

    for validation_x, validation_y in splits:
        originals = (validation_x.copy(), validation_y.copy())
        loss_calls.clear()
        ap_calls.clear()
        batch_labels.clear()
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
        # Each row the loss sees carries its own training label, so no row is relabelled.
        training_batches = [rows for is_training, rows in model.calls if is_training]
        for rows, labels in zip(training_batches, batch_labels, strict=True):
            for row, label in zip(rows, labels, strict=True):
                assert (row.numpy().tobytes(), label.item()) in training_pairs
        epochs = model.epochs()
        assert len(epochs) == 3
        for rows_trained, rows_scored in epochs:
            if option == "oversample":
                assert rows_trained.shape[0] > train_x.shape[0]
            else:
                assert rows_trained.shape[0] == train_x.shape[0]
            assert torch.equal(rows_scored, torch.from_numpy(validation_x))
        np.testing.assert_array_equal(validation_x, originals[0])
        np.testing.assert_array_equal(validation_y, originals[1])

    assert train_losses[0] == train_losses[1]


@pytest.mark.parametrize("option", IMBALANCE_OPTIONS)
def test_each_treatment_steps_on_its_own_loss_and_rows(option, monkeypatch):
    train_x, train_y = _split(120, 12, seed=1)
    validation_x, validation_y = _split(40, 4, seed=2)
    start = build_model("mlp", N_FEATURES, dropout=0.0, seed=0)
    # One batch holds every row, so the step's gradient doesn't depend on the shuffle.
    config = TrainingConfig(imbalance=option, seed=5, batch_size=1000, max_epochs=1)
    stepped_gradients = []

    class RecordingAdamW(torch.optim.AdamW):
        def step(self, closure=None):
            parameters = [p for group in self.param_groups for p in group["params"]]
            stepped_gradients.append([p.grad.clone() for p in parameters])
            return super().step(closure)

    monkeypatch.setattr(torch.optim, "AdamW", RecordingAdamW)

    result = train_model(copy.deepcopy(start), config, train_x, train_y, validation_x, validation_y)

    def loss_and_gradients(loss_function, x, y):
        model = copy.deepcopy(start)
        loss = loss_function(model(torch.from_numpy(x)), torch.from_numpy(y))
        loss.backward()
        return loss.item(), [p.grad for p in model.parameters()]

    rows_x, rows_y = train_x, train_y
    if option == "oversample":
        rows_x, rows_y = oversample_minority(train_x, train_y, seed=5)
    expected_loss, expected = loss_and_gradients(make_loss(option, train_y), rows_x, rows_y)
    _, plain = loss_and_gradients(nn.BCEWithLogitsLoss(), train_x, train_y)
    [gradients] = stepped_gradients

    assert result.history[0].train_loss == pytest.approx(expected_loss, rel=1e-5)
    for got, want in zip(gradients, expected, strict=True):
        torch.testing.assert_close(got, want)
    if option != "standard":
        assert not all(torch.allclose(g, p) for g, p in zip(gradients, plain, strict=True))


def test_predictions_are_batched_and_handle_no_rows():
    model = build_model("mlp", N_FEATURES, dropout=0.3, seed=0)
    features, _ = _split(10, 1, seed=1)

    logits = predict_logits(model, features)

    assert logits.dtype == np.float64
    # float32 kernels may round differently for other batch sizes, as they do on x86_64 CPUs.
    np.testing.assert_allclose(
        predict_logits(model, features, batch_size=3), logits, rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(predict_scores(model, features), 1 / (1 + np.exp(-logits)))
    assert predict_logits(model, np.empty((0, N_FEATURES))).shape == (0,)
    with pytest.raises(ValueError, match="batch_size"):
        predict_logits(model, features, batch_size=0)


class _FixedLogits(nn.Module):
    """Returns the same logits, one per row, whatever the rows hold."""

    def __init__(self, logits: list[float]) -> None:
        super().__init__()
        self.logits = torch.tensor(logits)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.logits[: features.shape[0]]


def test_a_logit_that_is_not_finite_becomes_the_largest_score():
    model = _FixedLogits([math.nan, math.inf, -math.inf, 1.5, -2.0])
    features = np.zeros((5, N_FEATURES), dtype=np.float32)

    logits = predict_logits(model, features)
    scores = predict_scores(model, features)

    assert logits.tolist() == [LARGEST_SCORE] * 3 + [1.5, -2.0]
    assert scores[:3].tolist() == [1.0] * 3
    np.testing.assert_allclose(scores[3:], 1 / (1 + np.exp(-np.array([1.5, -2.0]))))


def test_an_mlp_that_overflows_on_the_rows_from_issue_41_gives_the_largest_score():
    big = 3.4e38
    columns = np.arange(N_FEATURES)
    ordinary, _ = _split(10, 1, seed=1)
    features = np.vstack(
        [
            np.full(N_FEATURES, 3e38),
            np.full(N_FEATURES, big),
            np.full(N_FEATURES, -big),
            np.where(columns % 2 == 0, big, -big),
            np.where(columns < N_FEATURES // 2, big, -big),
            ordinary[0],
        ]
    ).astype(np.float32)
    model = build_model("mlp", N_FEATURES, dropout=0.0, seed=0)
    raw = training._logits(model, features)
    assert math.isnan(raw[0])
    assert math.isfinite(raw[-1])

    logits = predict_logits(model, features)

    assert np.isfinite(logits).all()
    np.testing.assert_array_equal(logits, np.where(np.isfinite(raw), raw, LARGEST_SCORE))


def test_read_only_arrays_and_numpy_integer_settings_are_accepted():
    # Prepared splits may arrive read-only (for example memory-mapped) with settings from NumPy.
    train_x, train_y = _split(60, 6, seed=1)
    validation_x, validation_y = _split(40, 4, seed=2)
    for array in (train_x, train_y, validation_x, validation_y):
        array.setflags(write=False)
    model = build_model("mlp", N_FEATURES, dropout=0.0, seed=0)
    config = TrainingConfig(seed=np.int64(3), max_epochs=np.int64(1), batch_size=np.int64(512))

    train_model(model, config, train_x, train_y, validation_x, validation_y)

    assert predict_logits(model, validation_x).shape == (40,)
    assert type(config.max_epochs) is int
    assert type(config.batch_size) is int


def _invalid_inputs():
    train_x, train_y = _split(40, 4, seed=1)
    validation_x, validation_y = _split(20, 2, seed=2)
    nan_x = train_x.copy()
    nan_x[0, 0] = math.nan
    # The mask hides the NaN from NumPy, but torch.from_numpy would still read it.
    masked_nan_x = np.ma.masked_array(nan_x, mask=np.isnan(nan_x))
    bad_y = train_y.copy()
    bad_y[0] = 2
    # np.asarray drops a mask, so a hidden label would train or score as a plain 0 or 1.
    first_row = np.arange(train_y.size) == 0
    masked_y = np.ma.masked_array(train_y, mask=first_row)
    masked_validation_y = np.ma.masked_array(validation_y, mask=first_row[: validation_y.size])
    return [
        ((train_x, train_y, validation_x, np.zeros_like(validation_y)), "both fraud"),
        ((train_x, train_y, validation_x[:, :28], validation_y), "same columns"),
        ((nan_x, train_y, validation_x, validation_y), "train_features must be finite"),
        ((masked_nan_x, train_y, validation_x, validation_y), "train_features must be finite"),
        ((train_x, bad_y, validation_x, validation_y), "0 or 1"),
        ((train_x, train_y[:-1], validation_x, validation_y), "one label per row"),
        ((train_x, masked_y, validation_x, validation_y), "train_labels must not be a masked"),
        (
            (train_x, train_y, validation_x, masked_validation_y),
            "validation_labels must not be a masked",
        ),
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
        ({"max_epochs": 2.0}, "max_epochs"),
        ({"max_epochs": math.nan}, "max_epochs"),
        ({"max_epochs": True}, "max_epochs"),
        ({"batch_size": 0}, "batch_size"),
        ({"batch_size": 2.0}, "batch_size"),
        ({"batch_size": math.nan}, "batch_size"),
        ({"batch_size": True}, "batch_size"),
        ({"imbalance": "smote"}, "unknown imbalance option"),
        ({"seed": -1}, "seed"),
        ({"seed": 2**32}, "seed"),
        ({"seed": 1.5}, "seed"),
        ({"seed": True}, "seed"),
        ({"oversample_ratio": 0.0}, "oversample_ratio"),
        ({"focal_gamma": -1.0}, "focal_gamma"),
        ({"focal_gamma": math.inf}, "focal_gamma"),
        ({"weight_decay": -0.1}, "weight_decay"),
        ({"weight_decay": math.inf}, "weight_decay"),
    ],
)
def test_settings_outside_the_approved_ranges_are_rejected(setting, message):
    with pytest.raises(ValueError, match=message):
        TrainingConfig(**setting)
