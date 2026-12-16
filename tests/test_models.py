import pytest
import torch
from torch import nn

from fraud_detection.models import MODEL_NAMES, build_model

N_FEATURES = [29, 31]


@pytest.mark.parametrize("name", MODEL_NAMES)
@pytest.mark.parametrize("n_features", N_FEATURES)
def test_each_row_gets_one_logit_in_training_and_eval_mode(name, n_features):
    model = build_model(name, n_features, dropout=0.2, seed=0)
    features = torch.randn(7, n_features)

    model.train()
    assert model(features).shape == (7,)
    assert model(features[:1]).shape == (1,)
    model.eval()
    with torch.no_grad():
        assert model(features).shape == (7,)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_seed_fixes_the_initial_weights(name):
    first = build_model(name, 29, dropout=0.1, seed=4).state_dict()
    same = build_model(name, 29, dropout=0.1, seed=4).state_dict()
    other = build_model(name, 29, dropout=0.1, seed=5).state_dict()

    assert all(torch.equal(first[key], same[key]) for key in first)
    assert not all(torch.equal(first[key], other[key]) for key in first)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_building_leaves_the_global_random_state_alone(name):
    before = torch.random.get_rng_state()

    build_model(name, 29, dropout=0.1, seed=6)

    assert torch.equal(torch.random.get_rng_state(), before)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_dropout_reaches_every_dropout_layer(name):
    model = build_model(name, 29, dropout=0.3, seed=0)

    assert {module.p for module in model.modules() if isinstance(module, nn.Dropout)} == {0.3}


@pytest.mark.parametrize("name", MODEL_NAMES)
@pytest.mark.parametrize("shape", [(7, 1), (7, 30), (7,), (7, 29, 1)])
def test_input_of_the_wrong_shape_is_rejected(name, shape):
    model = build_model(name, 29, dropout=0.0, seed=0)

    with pytest.raises(ValueError, match=r"expected input of shape \(batch, 29\)"):
        model(torch.zeros(shape))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"name": "mlp", "n_features": 29, "dropout": 0.5}, "dropout"),
        ({"name": "mlp", "n_features": 29, "dropout": -0.1}, "dropout"),
        ({"name": "cnn", "n_features": 29, "dropout": 0.1}, "unknown model"),
        ({"name": "mlp", "n_features": 0, "dropout": 0.1}, "n_features"),
    ],
)
def test_invalid_settings_are_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        build_model(**kwargs, seed=0)
