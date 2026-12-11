"""
Tests for the losses applied to tracking task residuals, including their values against
closed-form expressions and their gradients against finite differences.
"""

import pytest
import numpy as np

from osimfit.costs import SquaredLoss, HuberLoss, PseudoHuberLoss

LOSSES = [SquaredLoss(), HuberLoss(0.05), PseudoHuberLoss(0.05)]
LOSS_IDS = ['squared', 'huber', 'pseudo_huber']

# Residuals with distances on both sides of delta = 0.05, including zero and one
# exactly at delta.
RESIDUALS = np.array([[0.0, 0.0, 0.0],
                      [0.01, 0.0, 0.0],
                      [0.0, 0.05, 0.0],
                      [0.06, 0.0, -0.08],
                      [0.1, 0.1, 0.1]])


def test_squared_loss_value_and_gradient():
    loss = SquaredLoss()
    assert np.array_equal(loss.value(RESIDUALS), np.sum(RESIDUALS**2, axis=1))
    assert np.array_equal(loss.gradient(RESIDUALS), 2.0 * RESIDUALS)


def test_huber_loss_value():
    delta = 0.05
    d = np.linalg.norm(RESIDUALS, axis=1)
    expected = np.where(d <= delta, d**2, 2.0 * delta * d - delta**2)
    assert np.allclose(HuberLoss(delta).value(RESIDUALS), expected,
                       rtol=0, atol=1e-15)


def test_pseudo_huber_loss_value():
    delta = 0.05
    d = np.linalg.norm(RESIDUALS, axis=1)
    expected = 2.0 * delta**2 * (np.sqrt(1.0 + (d / delta)**2) - 1.0)
    assert np.allclose(PseudoHuberLoss(delta).value(RESIDUALS), expected,
                       rtol=0, atol=1e-15)


def test_pseudo_huber_loss_limits():
    # For d << delta, the loss approaches d**2.
    assert PseudoHuberLoss(10.0).value(np.array([[0.1, 0.0, 0.0]]))[0] == (
        pytest.approx(0.01, rel=1e-4))
    # For d >> delta, the loss approaches 2 * delta * d - 2 * delta**2.
    delta, d = 1e-3, 0.2
    assert PseudoHuberLoss(delta).value(np.array([[0.0, d, 0.0]]))[0] == (
        pytest.approx(2.0 * delta * d - 2.0 * delta**2, rel=1e-4))


@pytest.mark.parametrize('loss', LOSSES, ids=LOSS_IDS)
def test_loss_gradient_matches_finite_differences(loss):
    # Avoid d = delta, where the Huber loss's gradient is not differentiable.
    residuals = np.delete(RESIDUALS, 2, axis=0)
    h = 1e-7
    fd = np.zeros_like(residuals)
    for i in range(3):
        step = np.zeros(3)
        step[i] = h
        fd[:, i] = (loss.value(residuals + step)
                    - loss.value(residuals - step)) / (2.0 * h)
    assert np.allclose(loss.gradient(residuals), fd, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize('loss', LOSSES, ids=LOSS_IDS)
def test_loss_is_isotropic(loss):
    # Rotating a residual leaves its loss unchanged and rotates its gradient.
    c, s = np.cos(0.7), np.sin(0.7)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    rotated = RESIDUALS @ R.T
    assert np.allclose(loss.value(rotated), loss.value(RESIDUALS),
                       rtol=0, atol=1e-15)
    assert np.allclose(loss.gradient(rotated), loss.gradient(RESIDUALS) @ R.T,
                       rtol=0, atol=1e-15)


@pytest.mark.parametrize('loss_type', [HuberLoss, PseudoHuberLoss])
def test_robust_loss_rejects_nonpositive_delta(loss_type):
    for delta in (0.0, -0.1):
        with pytest.raises(ValueError, match='delta'):
            loss_type(delta)
