import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from fraud_detection.imbalance import (
    FocalLoss,
    make_loss,
    oversample_minority,
    positive_class_weight,
)


def _per_row_focal_fraction(logit: float, gamma: float) -> float:
    logits, labels = torch.tensor([logit]), torch.tensor([1.0])
    return (
        FocalLoss(gamma)(logits, labels) / F.binary_cross_entropy_with_logits(logits, labels)
    ).item()


def test_focal_loss_with_gamma_zero_is_bce():
    logits = torch.tensor([-3.0, -0.5, 0.0, 0.7, 4.0])
    labels = torch.tensor([0.0, 1.0, 1.0, 0.0, 1.0])

    torch.testing.assert_close(
        FocalLoss(0.0)(logits, labels), F.binary_cross_entropy_with_logits(logits, labels)
    )


def test_focal_loss_at_an_undecided_row_is_a_quarter_of_bce():
    # p_t = 0.5, so BCE is log 2 and (1 - p_t) ** 2 is 1/4.
    loss = FocalLoss(2.0)(torch.tensor([0.0]), torch.tensor([1.0]))

    assert loss.item() == pytest.approx(math.log(2) / 4)


def test_focal_loss_shrinks_confident_correct_rows_far_more_than_wrong_ones():
    assert _per_row_focal_fraction(4.0, gamma=2.0) < 0.001
    assert _per_row_focal_fraction(-4.0, gamma=2.0) > 0.9


def test_focal_loss_gradient_stays_finite_when_bce_is_exactly_zero():
    logits = torch.tensor([1000.0], requires_grad=True)
    labels = torch.tensor([1.0])
    assert F.binary_cross_entropy_with_logits(logits, labels).item() == 0.0

    FocalLoss(0.5)(logits, labels).backward()

    assert torch.isfinite(logits.grad).all()


def test_focal_loss_refuses_a_negative_gamma():
    with pytest.raises(ValueError, match="gamma"):
        FocalLoss(-1.0)


def test_class_weight_is_legitimate_over_fraud():
    assert positive_class_weight([0] * 8 + [1] * 2) == 4.0


@pytest.mark.parametrize("labels", [[0, 0, 0], [1, 1], [0, 1, 2]])
def test_class_weight_needs_both_classes_and_binary_labels(labels):
    with pytest.raises(ValueError, match="labels"):
        positive_class_weight(labels)


def test_weighted_loss_takes_its_weight_from_the_labels_it_is_given():
    loss = make_loss("weighted", np.array([0] * 8 + [1] * 2))
    fraud_logit, fraud_label = torch.tensor([0.3]), torch.tensor([1.0])

    assert loss.pos_weight.item() == 4.0
    torch.testing.assert_close(
        loss(fraud_logit, fraud_label),
        4.0 * F.binary_cross_entropy_with_logits(fraud_logit, fraud_label),
    )


@pytest.mark.parametrize("option", ["standard", "oversample"])
def test_standard_and_oversample_use_unweighted_bce(option):
    logits = torch.tensor([-1.0, 2.0, 0.5])
    labels = torch.tensor([0.0, 1.0, 1.0])

    loss = make_loss(option, np.array([0] * 9 + [1]))

    torch.testing.assert_close(
        loss(logits, labels), F.binary_cross_entropy_with_logits(logits, labels)
    )


def test_focal_option_uses_the_given_gamma():
    logits = torch.tensor([-1.0, 2.0, 0.5])
    labels = torch.tensor([0.0, 1.0, 1.0])

    loss = make_loss("focal", np.array([0, 1]), focal_gamma=1.5)

    torch.testing.assert_close(loss(logits, labels), FocalLoss(1.5)(logits, labels))


def test_unknown_imbalance_option_is_rejected():
    with pytest.raises(ValueError, match="unknown imbalance option"):
        make_loss("smote", np.array([0, 1]))


def _training_rows(n_legitimate: int, n_fraud: int) -> tuple[np.ndarray, np.ndarray]:
    """Rows whose first column is the row number, so every copy can be traced to its original."""
    labels = np.zeros(n_legitimate + n_fraud, dtype=np.float32)
    labels[np.random.default_rng(0).choice(labels.size, size=n_fraud, replace=False)] = 1
    noise = np.random.default_rng(1).normal(size=(labels.size, 3))
    return np.column_stack((np.arange(labels.size), noise)).astype(np.float32), labels


@pytest.mark.parametrize(
    ("ratio", "n_legitimate", "n_fraud", "expected_fraud"),
    [(1.0, 20, 3, 20), (0.25, 22, 3, 6), (0.1, 30, 1, 3), (0.1, 22, 3, 3)],
)
def test_oversampling_appends_copies_of_fraud_rows_only(
    ratio, n_legitimate, n_fraud, expected_fraud
):
    features, labels = _training_rows(n_legitimate, n_fraud)

    new_features, new_labels = oversample_minority(features, labels, ratio=ratio, seed=5)

    np.testing.assert_array_equal(new_features[: labels.size], features)
    np.testing.assert_array_equal(new_labels[: labels.size], labels)
    copies, copy_labels = new_features[labels.size :], new_labels[labels.size :]
    sources = copies[:, 0].astype(int)
    assert (copy_labels == 1).all()
    assert (labels[sources] == 1).all()
    np.testing.assert_array_equal(copies, features[sources])
    assert np.count_nonzero(new_labels == 0) == n_legitimate
    assert np.count_nonzero(new_labels == 1) == expected_fraud


def test_oversampling_follows_its_seed():
    features, labels = _training_rows(20, 3)

    first = oversample_minority(features, labels, seed=1)
    same = oversample_minority(features, labels, seed=1)
    other = oversample_minority(features, labels, seed=2)

    np.testing.assert_array_equal(first[0], same[0])
    assert not np.array_equal(first[0], other[0])


def test_oversampling_leaves_its_inputs_alone():
    features, labels = _training_rows(20, 3)
    original_features, original_labels = features.copy(), labels.copy()

    new_features, new_labels = oversample_minority(features, labels, seed=1)
    new_features[:] = -1
    new_labels[:] = -1

    np.testing.assert_array_equal(features, original_features)
    np.testing.assert_array_equal(labels, original_labels)


@pytest.mark.parametrize(
    ("labels", "ratio", "message"),
    [
        ([0, 0, 0], 1.0, "fraud row"),
        ([0, 1, 0], 0.0, "ratio"),
        ([0, 1, 0], 1.5, "ratio"),
        ([0, 1], 1.0, "same number of rows"),
        ([0, 1, 2], 1.0, "0 or 1"),
    ],
)
def test_oversampling_rejects_invalid_input(labels, ratio, message):
    with pytest.raises(ValueError, match=message):
        oversample_minority(np.zeros((3, 2)), np.array(labels), ratio=ratio, seed=0)
