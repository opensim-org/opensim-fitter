import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass


class TrackingLoss(ABC):
    """
    A base class for losses applied to each tracking task's error. A loss is a function
    ``rho(r)`` of a task's residual ``r``, the difference between the model's and the
    reference's position expressed in Ground, so that the task's weighted cost is
    ``w * rho(r)`` and its gradient with respect to ``r`` is ``w * drho/dr``.
    """

    @abstractmethod
    def value(self, residuals: np.ndarray) -> np.ndarray:
        """
        Return the loss, ``rho(r)``, of each task's residual.

        Parameters
        ----------
        residuals: np.ndarray, shape (num_tasks, 3)
            Each task's residual, expressed in Ground.

        Returns
        -------
        np.ndarray, shape (num_tasks,)
            Each task's loss.
        """

    @abstractmethod
    def gradient(self, residuals: np.ndarray) -> np.ndarray:
        """
        Return the gradient of the loss, ``drho/dr``, at each task's residual.

        Parameters
        ----------
        residuals: np.ndarray, shape (num_tasks, 3)
            Each task's residual, expressed in Ground.

        Returns
        -------
        np.ndarray, shape (num_tasks, 3)
            Each task's loss gradient, expressed in Ground.
        """


class SquaredLoss(TrackingLoss):
    """
    The squared loss, ``rho(r) = ||r||**2``.
    """

    def value(self, residuals):
        return np.sum(residuals * residuals, axis=1)

    def gradient(self, residuals):
        return 2.0 * residuals


@dataclass(frozen=True)
class HuberLoss(TrackingLoss):
    """
    The Huber loss. With error distance ``d = ||r||``, the loss is ``d**2`` for
    ``d <= delta`` and ``2 * delta * d - delta**2`` otherwise, which matches the
    squared loss in value and slope at ``d == delta``. The loss has a continuous first
    derivative, but its second derivative is discontinuous at ``d == delta``.

    Parameters
    ----------
    delta: float
        The error distance beyond which the loss grows linearly. Must be positive.
    """
    delta: float

    def __post_init__(self):
        if self.delta <= 0:
            raise ValueError(
                f'Expected delta to be positive, but got {self.delta}.')

    def value(self, residuals):
        squared_errors = np.sum(residuals * residuals, axis=1)
        distances = np.sqrt(squared_errors)
        return np.where(distances > self.delta,
                        2.0 * self.delta * distances - self.delta**2,
                        squared_errors)

    def gradient(self, residuals):
        # 2 * r within delta, and 2 * delta * r / d beyond it.
        distances = np.linalg.norm(residuals, axis=1)
        scales = np.where(distances > self.delta,
                          self.delta / np.maximum(distances, self.delta), 1.0)
        return 2.0 * scales[:, None] * residuals


@dataclass(frozen=True)
class PseudoHuberLoss(TrackingLoss):
    """
    The pseudo-Huber loss. With error distance ``d = ||r||``, the loss is
    ``2 * delta**2 * (sqrt(1 + (d / delta)**2) - 1)``, a smooth approximation of the
    Huber loss that behaves like the squared loss ``d**2`` for ``d << delta`` and grows
    linearly, like ``2 * delta * d``, for ``d >> delta``.

    Parameters
    ----------
    delta: float
        The error distance around which the loss transitions from quadratic to linear
        growth. Must be positive.
    """
    delta: float

    def __post_init__(self):
        if self.delta <= 0:
            raise ValueError(
                f'Expected delta to be positive, but got {self.delta}.')

    def value(self, residuals):
        squared_errors = np.sum(residuals * residuals, axis=1)
        return 2.0 * self.delta**2 * (
            np.sqrt(1.0 + squared_errors / self.delta**2) - 1.0)

    def gradient(self, residuals):
        squared_errors = np.sum(residuals * residuals, axis=1)
        scales = 1.0 / np.sqrt(1.0 + squared_errors / self.delta**2)
        return 2.0 * scales[:, None] * residuals
