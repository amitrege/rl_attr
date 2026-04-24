"""Terminal targets used by experiment cases."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class IdentityTarget:
    """Return a designated state coordinate."""

    index: int | None = None

    def __call__(self, theta: Any) -> float:
        arr = np.asarray(theta, dtype=float)
        if self.index is None:
            return float(arr.reshape(-1)[0]) if arr.ndim > 0 else float(arr)
        return float(arr.reshape(-1)[self.index])


@dataclass(frozen=True)
class AverageRewardTarget:
    """Expected reward of the terminal policy under a fixed context mix."""

    context_weights: Mapping[int, float]
    reward_probabilities: Mapping[tuple[int, int], float]

    def __call__(self, theta: Any) -> float:
        probabilities = np.asarray(theta, dtype=float).reshape(-1)
        total = 0.0
        for context, weight in self.context_weights.items():
            p_one = float(probabilities[int(context)])
            total += float(weight) * (
                p_one * float(self.reward_probabilities[(int(context), 1)])
                + (1.0 - p_one) * float(self.reward_probabilities[(int(context), 0)])
            )
        return float(total)
