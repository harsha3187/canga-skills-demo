import copy
import math

import numpy as np
import pytest
import torch
from torch import nn

from fraud_detection import training
from fraud_detection.autoencoder import (
    MAX_ANOMALY_SCORE,
    PretrainingConfig,
    PretrainingResult,
    build_autoencoder,
    build_encoder_classifier,
    predict_anomaly_scores,
    pretrain_autoencoder,
)
from fraud_detection.evaluation import LARGEST_SCORE
from fraud_detection.metrics import average_precision
from fraud_detection.models import build_model
from fraud_detection.synthetic import LABEL_COLUMN, make_transactions
from fraud_detection.training import PATIENCE, TrainingConfig, predict_logits, train_model

N_FEATURES = 29
LOW_RANK_FEATURES = 28
# Fixed for every split, so training and validation rows share one plane.
_PROJECTION = np.random.default_rng(0).standard_normal((4, LOW_RANK_FEATURES)) / 2.0


def _split(n_rows: int, fraud_count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic V1..V28 and log1p(Amount) as float32 arrays; a test stand-in for #21's features."""
    rows = make_transactions(n_rows, fraud_count=fraud_count, seed=seed)
    features = [[row[f"V{i}"] for i in range(1, 29)] + [math.log1p(row["Amount"])] for row in rows]
    labels = [row[LABEL_COLUMN] for row in rows]
    return np.array(features, dtype=np.float32), np.array(labels, dtype=np.float32)


def _low_rank_split(n_rows: int, fraud_count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic rows where only a trained autoencoder can tell fraud apart.

    make_transactions fraud rows are larger than legitimate ones, so even an untrained autoencoder
    ranks them first. Here legitimate rows lie near a 4-dimensional plane, and fraud rows have the
    same size but lie off it.
    """
    rows = make_transactions(n_rows, fraud_count=fraud_count, seed=seed)
    v = np.array([[row[f"V{i}"] for i in range(1, 29)] for row in rows])
    labels = np.array([row[LABEL_COLUMN] for row in rows], dtype=np.float32)
    legitimate = labels == 0
    features = np.empty_like(v)
    features[legitimate] = v[legitimate, :4] @ _PROJECTION + 0.05 * v[legitimate]
    # make_transactions draws fraud V1..V28 around 2.0; centre them on 0 like legitimate rows.
    features[~legitimate] = v[~legitimate] - 2.0
    return features.astype(np.float32), labels


def _record_calls(model: nn.Module) -> list[tuple[bool, torch.Tensor]]:
    """Record the mode and the input rows of every forward call of model."""
    calls: list[tuple[bool, torch.Tensor]] = []

    def hook(module, args):
        calls.append((module.training, args[0].detach().clone()))

    model.register_forward_pre_hook(hook)
    return calls


def _epochs(calls: list[tuple[bool, torch.Tensor]]) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Return (training rows, validation rows) per epoch; each epoch ends with validation."""
    epochs, training_batches, validation_batches = [], [], []
    for index, (is_training, rows) in enumerate(calls):
        (training_batches if is_training else validation_batches).append(rows)
        next_is_training = index + 1 < len(calls) and calls[index + 1][0]
        if not is_training and (next_is_training or index + 1 == len(calls)):
            epochs.append((torch.cat(training_batches), torch.cat(validation_batches)))
            training_batches, validation_batches = [], []
    return epochs


def _same_weights(first: dict[str, torch.Tensor], second: dict[str, torch.Tensor]) -> bool:
    return first.keys() == second.keys() and all(torch.equal(first[k], second[k]) for k in first)


class _FixedReconstruction(nn.Module):
    """Returns the same reconstruction whatever the input."""

    def __init__(self, reconstruction: torch.Tensor) -> None:
        super().__init__()
        self.reconstruction = reconstruction

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.reconstruction


def _pretrained(dropout: float = 0.1) -> tuple[PretrainingResult, tuple[np.ndarray, ...]]:
    data = (*_split(200, 20, seed=1), *_split(100, 10, seed=2))
    model = build_autoencoder(N_FEATURES, dropout=dropout, seed=0)
    return pretrain_autoencoder(model, PretrainingConfig(batch_size=64, max_epochs=2), *data), data


def test_the_anomaly_score_is_the_mean_squared_reconstruction_error():
    rows = np.array([[0.0, 0.0], [1.0, 1.0], [3.0, 4.0]], dtype=np.float32)

    scores = predict_anomaly_scores(_FixedReconstruction(torch.zeros(3, 2)), rows)

    assert scores.dtype == np.float64
    assert scores.tolist() == [0.0, 1.0, 12.5]

    model = build_autoencoder(N_FEATURES, dropout=0.0, seed=0)
    features, _ = _split(20, 2, seed=1)
    with torch.no_grad():
        rebuilt = model(torch.from_numpy(features)).double().numpy()
    expected = np.square(rebuilt - features.astype(np.float64)).mean(axis=1)

    np.testing.assert_allclose(predict_anomaly_scores(model, features), expected, rtol=1e-12)


def test_pretraining_on_legitimate_rows_learns_to_rank_fraud_first():
    train_x, train_y = _low_rank_split(400, 40, seed=10)
    validation_x, validation_y = _low_rank_split(200, 10, seed=20)
    model = build_autoencoder(LOW_RANK_FEATURES, dropout=0.0, seed=0)
    before = predict_anomaly_scores(model, validation_x)

    result = pretrain_autoencoder(
        model,
        PretrainingConfig(learning_rate=0.003, batch_size=32, max_epochs=20),
        train_x,
        train_y,
        validation_x,
        validation_y,
    )

    after = predict_anomaly_scores(result.model, validation_x)
    legitimate = validation_y == 0
    assert average_precision(validation_y, before) < 0.3
    assert result.best_validation_average_precision > 0.9
    assert average_precision(validation_y, after) == result.best_validation_average_precision
    assert after[legitimate].mean() < 0.1 * before[legitimate].mean()


def test_the_classifier_starts_from_the_checkpoint_encoder():
    pretrained, (*_, validation_x, _) = _pretrained(dropout=0.1)
    random_state = torch.random.get_rng_state()

    classifier = build_encoder_classifier(pretrained, dropout=0.3, seed=5)

    assert torch.equal(torch.random.get_rng_state(), random_state)
    assert classifier.training
    assert classifier.n_features == N_FEATURES
    checkpoint = pretrained.model.encoder.state_dict()
    copied = classifier.encoder.state_dict()
    assert _same_weights(copied, checkpoint)
    assert all(copied[key].data_ptr() != checkpoint[key].data_ptr() for key in checkpoint)
    same_seed = build_encoder_classifier(pretrained, dropout=0.3, seed=5)
    other_seed = build_encoder_classifier(pretrained, dropout=0.3, seed=6)
    assert _same_weights(same_seed.head.state_dict(), classifier.head.state_dict())
    assert not _same_weights(other_seed.head.state_dict(), classifier.head.state_dict())
    assert [m.p for m in classifier.modules() if isinstance(m, nn.Dropout)] == [0.3, 0.3]
    assert [m.p for m in pretrained.model.modules() if isinstance(m, nn.Dropout)] == [0.1, 0.1]
    assert classifier(torch.from_numpy(validation_x)).shape == (100,)
    # A raw logit, never a probability: a zero head outputs exactly its bias.
    with torch.no_grad():
        classifier.head[-1].weight.zero_()
        classifier.head[-1].bias.fill_(-3.0)
    assert predict_logits(classifier, validation_x).tolist() == [-3.0] * 100


def test_fine_tuning_reuses_the_checkpoint_and_leaves_the_anomaly_scores_unchanged():
    pretrained, (train_x, train_y, validation_x, validation_y) = _pretrained()
    checkpoint = copy.deepcopy(pretrained.model.state_dict())
    anomaly_scores = predict_anomaly_scores(pretrained.model, validation_x)
    classifier = build_encoder_classifier(pretrained, dropout=0.1, seed=5)

    # No weight decay, so the encoder can only move because the labeled loss has a gradient there.
    tuned = train_model(
        classifier,
        TrainingConfig(imbalance="weighted", weight_decay=0.0, batch_size=64, max_epochs=3),
        train_x,
        train_y,
        validation_x,
        validation_y,
    )

    tuned_encoder = tuned.model.encoder.state_dict()
    checkpoint_encoder = pretrained.model.encoder.state_dict()
    assert any(not torch.equal(tuned_encoder[k], checkpoint_encoder[k]) for k in tuned_encoder)
    assert _same_weights(pretrained.model.state_dict(), checkpoint)
    np.testing.assert_array_equal(
        predict_anomaly_scores(pretrained.model, validation_x), anomaly_scores
    )
    assert tuned.best_validation_average_precision == average_precision(
        validation_y, predict_logits(tuned.model, validation_x)
    )


def test_fraud_rows_in_the_training_input_are_detected_and_never_trained_on():
    train_x, train_y = _split(300, 30, seed=1)
    validation_x, validation_y = _split(100, 10, seed=2)
    start = build_autoencoder(N_FEATURES, dropout=0.2, seed=0)
    config = PretrainingConfig(seed=7, batch_size=64, max_epochs=3)
    model = copy.deepcopy(start)
    calls = _record_calls(model)

    result = pretrain_autoencoder(model, config, train_x, train_y, validation_x, validation_y)

    assert result.legitimate_rows == 270
    assert result.excluded_fraud_rows == 30
    legitimate_x = train_x[train_y == 0]
    legitimate_rows = sorted(row.tobytes() for row in legitimate_x)
    epochs = _epochs(calls)
    assert len(epochs) == len(result.history) == 3
    for rows_trained, rows_scored in epochs:
        # Every legitimate training row, each once, and nothing else.
        assert sorted(row.numpy().tobytes() for row in rows_trained) == legitimate_rows
        assert torch.equal(rows_scored, torch.from_numpy(validation_x))

    alone = pretrain_autoencoder(
        copy.deepcopy(start), config, legitimate_x, np.zeros(270), validation_x, validation_y
    )

    assert alone.excluded_fraud_rows == 0
    assert alone.history == result.history
    assert _same_weights(alone.model.state_dict(), result.model.state_dict())


def test_the_checkpoint_is_the_best_validation_epoch(monkeypatch):
    train_x, train_y = _split(60, 10, seed=1)
    validation_x, validation_y = _split(40, 5, seed=2)
    model = build_autoencoder(N_FEATURES, dropout=0.0, seed=0)
    scripted = [0.50, 0.60, 0.60, 0.55, 0.70, 0.65, 0.70, 0.60, 0.60, 0.60, 0.90]
    script = iter(scripted)
    weights_at_scoring = []

    def scripted_average_precision(labels, scores):
        weights_at_scoring.append(copy.deepcopy(model.state_dict()))
        return next(script)

    # Pretraining computes each epoch's AP with training's helper, as train_model does.
    monkeypatch.setattr(training, "average_precision", scripted_average_precision)

    result = pretrain_autoencoder(
        model, PretrainingConfig(batch_size=16), train_x, train_y, validation_x, validation_y
    )

    # Epochs 1, 2 and 5 improve; ties (epochs 3 and 7) do not; epochs 6 to 10 do not, so training
    # stops after epoch 10 and never sees the 0.90.
    assert PATIENCE == 5
    assert [epoch.validation_average_precision for epoch in result.history] == scripted[:10]
    assert result.best_epoch == 5
    assert result.best_validation_average_precision == 0.70
    assert result.stopped_early
    assert not result.model.training
    assert not _same_weights(weights_at_scoring[4], weights_at_scoring[9])
    assert _same_weights(result.model.state_dict(), weights_at_scoring[4])


def test_pretraining_stops_for_time_with_the_best_checkpoint(monkeypatch):
    train_x, train_y = _split(60, 10, seed=1)
    validation_x, validation_y = _split(40, 5, seed=2)
    model = build_autoencoder(N_FEATURES, dropout=0.0, seed=0)
    script = iter([0.7, 0.6, 0.9])
    weights_at_scoring = []
    now = [0.0]

    def scripted_average_precision(labels, scores):
        weights_at_scoring.append(copy.deepcopy(model.state_dict()))
        now[0] += 100.0
        return next(script)

    # Each epoch takes 100 s; a third would end at 300 s, past the 250 s budget.
    monkeypatch.setattr(training, "average_precision", scripted_average_precision)

    result = pretrain_autoencoder(
        model,
        PretrainingConfig(batch_size=16),
        train_x,
        train_y,
        validation_x,
        validation_y,
        time_budget_seconds=250.0,
        clock=lambda: now[0],
    )

    assert len(result.history) == 2
    assert result.stopped_for_time
    assert not result.stopped_early
    assert _same_weights(result.model.state_dict(), weights_at_scoring[0])


def test_the_scores_that_chose_the_checkpoint_are_the_scores_served(monkeypatch):
    train_x, train_y = _split(200, 20, seed=1)
    validation_x, validation_y = _split(100, 10, seed=2)
    ap_calls = []

    def recording_average_precision(labels, scores):
        ap_calls.append((np.array(labels, copy=True), np.array(scores, copy=True)))
        return average_precision(labels, scores)

    monkeypatch.setattr(training, "average_precision", recording_average_precision)

    result = pretrain_autoencoder(
        build_autoencoder(N_FEATURES, dropout=0.3, seed=0),
        PretrainingConfig(batch_size=64, max_epochs=4),
        train_x,
        train_y,
        validation_x,
        validation_y,
    )

    served = predict_anomaly_scores(result.model, validation_x)
    assert len(ap_calls) == len(result.history) == 4
    for labels, _ in ap_calls:
        np.testing.assert_array_equal(labels, validation_y)
    # The checkpoint is an earlier epoch, so serving must use the restored weights to match.
    assert result.best_epoch < len(result.history)
    np.testing.assert_array_equal(ap_calls[result.best_epoch - 1][1], served)
    assert result.best_validation_average_precision == average_precision(validation_y, served)


def _pretrain(*data, **keywords):
    model = build_autoencoder(N_FEATURES, dropout=0.0, seed=0)
    return pretrain_autoencoder(
        model, PretrainingConfig(batch_size=16, max_epochs=2), *data, **keywords
    )


def _train(*data, **keywords):
    model = build_model("mlp", N_FEATURES, dropout=0.0, seed=0)
    return train_model(model, TrainingConfig(batch_size=16, max_epochs=2), *data, **keywords)


@pytest.mark.parametrize("train", [_pretrain, _train], ids=["pretrain_autoencoder", "train_model"])
def test_each_epoch_ap_counts_the_refused_validation_rows_flagged(train, monkeypatch):
    train_x, train_y = _split(60, 10, seed=1)
    validation_x, validation_y = _split(40, 5, seed=2)
    legitimate = validation_y == 0
    scored = (train_x, train_y, validation_x[legitimate], validation_y[legitimate])
    ap_calls = []

    def recording_average_precision(labels, scores):
        ap_calls.append((np.array(labels, copy=True), np.array(scores, copy=True)))
        return average_precision(labels, scores)

    monkeypatch.setattr(training, "average_precision", recording_average_precision)

    # Only legitimate rows are scored. A refused fraud row gives the epoch AP its fraud, and it and
    # a refused legitimate row are both flagged at the largest score (#128).
    result = train(*scored, refused_validation_labels=[1, 0])

    assert len(ap_calls) == len(result.history) == 2
    for labels, scores in ap_calls:
        np.testing.assert_array_equal(labels, [*validation_y[legitimate], 1, 0])
        assert scores.shape == (legitimate.sum() + 2,)
        assert scores[-2:].tolist() == [LARGEST_SCORE, LARGEST_SCORE]
    for refused, message in [
        ([0], "both fraud and legitimate rows, refused rows included"),
        ([2], "refused_validation_labels must be 0 or 1"),
        (np.ma.masked_array([1], mask=[True]), "refused_validation_labels must not be a masked"),
    ]:
        with pytest.raises(ValueError, match=message):
            train(*scored, refused_validation_labels=refused)


def test_anomaly_scores_ignore_dropout_and_batching_and_handle_no_rows():
    model = build_autoencoder(N_FEATURES, dropout=0.3, seed=0)
    features, _ = _split(10, 1, seed=1)

    scores = predict_anomaly_scores(model, features)
    model.train()

    np.testing.assert_array_equal(predict_anomaly_scores(model, features), scores)
    assert scores.dtype == np.float64
    assert (scores >= 0).all()
    # float32 kernels may round differently for other batch sizes, as they do on x86_64 CPUs.
    np.testing.assert_allclose(
        predict_anomaly_scores(model, features, batch_size=3), scores, rtol=1e-5, atol=1e-6
    )
    assert predict_anomaly_scores(model, np.empty((0, N_FEATURES))).shape == (0,)
    with pytest.raises(ValueError, match="batch_size"):
        predict_anomaly_scores(model, features, batch_size=0)
    with pytest.raises(ValueError, match="reconstruction of shape"):
        predict_anomaly_scores(build_model("mlp", N_FEATURES, dropout=0.0, seed=0), features)


def test_a_nan_or_infinite_reconstruction_error_gets_the_maximum_score():
    model = build_autoencoder(N_FEATURES, dropout=0.0, seed=0)
    ordinary, _ = _split(4, 1, seed=1)
    # Finite in float32, so it passes input checks, but its reconstruction error is not finite.
    extreme = np.full((1, N_FEATURES), 3e38, dtype=np.float32)

    scores = predict_anomaly_scores(model, np.concatenate([ordinary[:2], extreme, ordinary[2:]]))

    assert np.isfinite(scores).all()
    assert scores[2] == MAX_ANOMALY_SCORE
    np.testing.assert_allclose(
        np.delete(scores, 2), predict_anomaly_scores(model, ordinary), rtol=1e-5, atol=1e-6
    )

    reconstruction = torch.tensor([[math.inf, 0.0], [math.nan, 0.0], [1.0, 1.0]])
    stub_scores = predict_anomaly_scores(_FixedReconstruction(reconstruction), np.zeros((3, 2)))

    assert stub_scores.tolist() == [MAX_ANOMALY_SCORE, MAX_ANOMALY_SCORE, 1.0]
    assert average_precision([1, 1, 0], stub_scores) == 1.0


def _scale_first_layer(model: nn.Module) -> None:
    # The forward pass overflows, so the very first loss is infinite.
    with torch.no_grad():
        model.encoder[0].weight.mul_(1e30)


def _poison_first_gradient(model: nn.Module) -> None:
    # The loss stays finite, but one layer's gradient turns NaN.
    model.encoder[0].weight.register_hook(lambda gradient: gradient * math.nan)


@pytest.mark.parametrize(
    ("diverge", "message"),
    [
        (_scale_first_layer, "reconstruction loss is not finite at epoch 1"),
        (_poison_first_gradient, "gradients are not finite at epoch 1"),
    ],
)
def test_pretraining_stops_on_a_non_finite_loss_or_gradient_before_stepping(diverge, message):
    data = (*_split(60, 6, seed=1), *_split(40, 4, seed=2))
    model = build_autoencoder(N_FEATURES, dropout=0.0, seed=0)
    diverge(model)
    weights = copy.deepcopy(model.state_dict())

    with pytest.raises(ValueError, match=message):
        pretrain_autoencoder(model, PretrainingConfig(), *data)

    assert _same_weights(model.state_dict(), weights)


class _PoisonedAdamW(torch.optim.AdamW):
    """AdamW that turns one weight NaN after its first step, whatever the gradients."""

    def step(self, closure=None):
        loss = super().step(closure)
        with torch.no_grad():
            self.param_groups[0]["params"][0].view(-1)[0] = math.nan
        return loss


def test_pretraining_stops_when_a_step_makes_the_weights_non_finite(monkeypatch):
    data = (*_split(60, 6, seed=1), *_split(40, 4, seed=2))
    monkeypatch.setattr(torch.optim, "AdamW", _PoisonedAdamW)

    with pytest.raises(ValueError, match="weights are not finite at epoch 1"):
        pretrain_autoencoder(
            build_autoencoder(N_FEATURES, dropout=0.0, seed=0), PretrainingConfig(), *data
        )


def test_pretraining_stops_when_adamw_squared_gradients_overflow():
    # The loss, gradients and weights all stay finite, but gradients this large overflow AdamW's
    # running average of squared gradients, and their updates to the weights would silently stop.
    train_x, train_y = _split(60, 6, seed=1)
    validation_x, validation_y = _split(40, 4, seed=2)
    data = (train_x * 1e12, train_y, validation_x * 1e12, validation_y)
    model = build_autoencoder(N_FEATURES, dropout=0.0, seed=0)
    calls = _record_calls(model)

    with pytest.raises(ValueError, match="optimizer state is not finite at epoch 1"):
        pretrain_autoencoder(model, PretrainingConfig(batch_size=16), *data)

    # It stops right after the step that overflowed, not at the end of the epoch.
    assert [is_training for is_training, _ in calls] == [True]


def test_pretraining_rejects_a_reconstruction_of_the_wrong_shape():
    data = (*_split(60, 6, seed=1), *_split(40, 4, seed=2))
    model = build_autoencoder(N_FEATURES, dropout=0.0, seed=0)
    # MSELoss would broadcast a (rows, 1) reconstruction against every feature.
    model.decoder[-1] = nn.Linear(64, 1)
    weights = copy.deepcopy(model.state_dict())

    with pytest.raises(ValueError, match="reconstruction of shape"):
        pretrain_autoencoder(model, PretrainingConfig(), *data)

    assert _same_weights(model.state_dict(), weights)


@pytest.mark.parametrize(("dropout", "batch_size"), [(0.0, 32), (0.3, 1000)])
def test_same_seed_gives_the_same_pretraining_whatever_the_global_random_state(dropout, batch_size):
    data = (*_split(200, 20, seed=1), *_split(100, 10, seed=2))
    start = build_autoencoder(N_FEATURES, dropout=dropout, seed=0)
    config = PretrainingConfig(seed=3, batch_size=batch_size, max_epochs=2)

    torch.manual_seed(111)
    first = pretrain_autoencoder(copy.deepcopy(start), config, *data)
    torch.manual_seed(12345)
    torch.rand(100)
    second = pretrain_autoencoder(copy.deepcopy(start), config, *data)

    assert first.history == second.history
    assert _same_weights(first.model.state_dict(), second.model.state_dict())


def test_pretraining_and_building_leave_the_global_random_state_alone():
    data = (*_split(100, 10, seed=1), *_split(50, 5, seed=2))
    before = torch.random.get_rng_state()

    model = build_autoencoder(N_FEATURES, dropout=0.3, seed=0)
    pretrain_autoencoder(model, PretrainingConfig(max_epochs=2), *data)

    assert torch.equal(torch.random.get_rng_state(), before)


def test_a_numpy_seed_becomes_a_plain_int():
    seed = PretrainingConfig(seed=np.int64(3)).seed

    assert seed == 3
    assert type(seed) is int


def _invalid_data():
    train_x, train_y = _split(40, 4, seed=1)
    validation_x, validation_y = _split(20, 2, seed=2)
    nan_x = train_x.copy()
    nan_x[0, 0] = math.nan
    bad_y = train_y.copy()
    bad_y[0] = 2
    # The fraud labels are masked and stored as 0; np.asarray alone would read them as legitimate.
    masked_y = np.ma.masked_array(np.zeros_like(train_y), mask=train_y == 1)
    return [
        ((train_x, train_y, validation_x, np.zeros_like(validation_y)), "both fraud"),
        ((train_x, train_y, validation_x[:, :28], validation_y), "same columns"),
        ((train_x[:, :28], train_y, validation_x[:, :28], validation_y), "model expects 29"),
        ((nan_x, train_y, validation_x, validation_y), "train_features must be finite"),
        ((train_x, bad_y, validation_x, validation_y), "train_labels must be 0 or 1"),
        ((train_x, np.ones_like(train_y), validation_x, validation_y), "at least one legitimate"),
        ((train_x, train_y[:-1], validation_x, validation_y), "one label per row"),
        ((train_x, train_y[:, None], validation_x, validation_y), "one label per row"),
        ((train_x, masked_y, validation_x, validation_y), "must not be a masked array"),
    ]


@pytest.mark.parametrize(("data", "message"), _invalid_data())
def test_invalid_data_is_rejected(data, message):
    model = build_autoencoder(N_FEATURES, dropout=0.0, seed=0)

    with pytest.raises(ValueError, match=message):
        pretrain_autoencoder(model, PretrainingConfig(max_epochs=1), *data)


@pytest.mark.parametrize(
    ("setting", "message"),
    [
        ({"learning_rate": 0.01}, "learning_rate"),
        ({"max_epochs": 51}, "max_epochs"),
        ({"batch_size": 0}, "batch_size"),
        ({"seed": -1}, "seed"),
        ({"weight_decay": -0.1}, "weight_decay"),
    ],
)
def test_pretraining_settings_outside_the_approved_ranges_are_rejected(setting, message):
    with pytest.raises(ValueError, match=message):
        PretrainingConfig(**setting)


def test_networks_outside_the_approved_settings_are_rejected():
    model = build_autoencoder(N_FEATURES, dropout=0.0, seed=0)
    result = PretrainingResult(
        model=model,
        best_epoch=1,
        best_validation_average_precision=1.0,
        history=(),
        stopped_early=False,
        legitimate_rows=1,
        excluded_fraud_rows=0,
    )
    data = (*_split(40, 4, seed=1), *_split(20, 2, seed=2))

    with pytest.raises(ValueError, match="dropout"):
        build_autoencoder(N_FEATURES, dropout=0.5, seed=0)
    with pytest.raises(ValueError, match="n_features"):
        build_autoencoder(0, dropout=0.0, seed=0)
    with pytest.raises(ValueError, match="dropout"):
        build_encoder_classifier(result, dropout=0.5, seed=0)
    # A bare autoencoder could be untrained; only a pretraining result proves the checkpoint.
    with pytest.raises(TypeError, match="PretrainingResult"):
        build_encoder_classifier(model, dropout=0.0, seed=0)
    with pytest.raises(TypeError, match="needs an Autoencoder"):
        pretrain_autoencoder(
            build_model("mlp", N_FEATURES, dropout=0.0, seed=0), PretrainingConfig(), *data
        )
