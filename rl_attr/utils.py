"""Numerical helpers."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np


def as_array(theta: Any) -> np.ndarray:
    """Convert a scalar or array-like state to a float array."""
    return np.asarray(theta, dtype=float)


def clone_theta(theta: Any) -> np.ndarray:
    """Return a copy of the state."""
    return np.array(theta, dtype=float, copy=True)


def maybe_scalar(theta: np.ndarray) -> float | np.ndarray:
    """Return a Python float for scalar arrays and an ndarray otherwise."""
    arr = np.asarray(theta, dtype=float)
    if arr.ndim == 0:
        return float(arr)
    if arr.ndim == 1 and arr.size == 1:
        return float(arr[0])
    return arr


def sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    """Numerically stable logistic sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def logit(p: float) -> float:
    """Numerically stable logit."""
    clipped = float(np.clip(p, 1e-12, 1.0 - 1e-12))
    return math.log(clipped / (1.0 - clipped))


def central_difference(
    fn: Callable[[float], float],
    point: float = 0.0,
    step: float = 1e-6,
) -> float:
    """Scalar central difference derivative."""
    return (fn(point + step) - fn(point - step)) / (2.0 * step)


def central_difference_state(
    fn: Callable[[float], Any],
    point: float = 0.0,
    step: float = 1e-6,
) -> float | np.ndarray:
    """Central difference for vector-valued states."""
    plus = as_array(fn(point + step))
    minus = as_array(fn(point - step))
    return maybe_scalar((plus - minus) / (2.0 * step))


def numerical_gradient(
    fn: Callable[[np.ndarray], float],
    theta: Any,
    step: float = 1e-6,
) -> np.ndarray:
    """Coordinate-wise numerical gradient."""
    arr = as_array(theta)
    flat = arr.reshape(-1)
    grad = np.zeros_like(flat)
    for idx in range(flat.size):
        direction = np.zeros_like(flat)
        direction[idx] = step
        plus = fn((flat + direction).reshape(arr.shape))
        minus = fn((flat - direction).reshape(arr.shape))
        grad[idx] = (plus - minus) / (2.0 * step)
    return grad.reshape(arr.shape)


def directional_derivative(
    fn: Callable[[np.ndarray], float],
    theta: Any,
    direction: Any,
    step: float = 1e-6,
) -> float:
    """Directional derivative along a supplied state direction."""
    direction_arr = as_array(direction)
    if np.allclose(direction_arr, 0.0):
        return 0.0
    theta_arr = as_array(theta)
    plus = fn(theta_arr + step * direction_arr)
    minus = fn(theta_arr - step * direction_arr)
    return float((plus - minus) / (2.0 * step))


def l2_norm(value: Any) -> float:
    """Euclidean norm."""
    return float(np.linalg.norm(as_array(value).reshape(-1), ord=2))


def ensure_output_dir(path: str | Path) -> Path:
    """Create and return an output directory."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def configure_matplotlib() -> None:
    """Point Matplotlib at a writable cache directory."""
    cache_dir = ensure_output_dir(Path(".mpl-cache"))
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir.resolve()))
