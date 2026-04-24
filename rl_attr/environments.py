"""Environment kernels for exact discrete simulations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np


@dataclass(frozen=True)
class FunctionalEnvironment:
    """Environment backed by a plain callable."""

    kernel_fn: Callable[[Any, tuple[Any, ...], int], Mapping[Any, float]]

    def kernel(self, theta: Any, history: tuple[Any, ...], step: int) -> Mapping[Any, float]:
        return {interaction: float(prob) for interaction, prob in self.kernel_fn(theta, history, step).items()}


@dataclass(frozen=True)
class TwoArmBernoulliBanditEnv:
    """Two-arm Bernoulli bandit with policy-controlled actions."""

    mu0: float
    mu1: float

    def kernel(self, theta: Any, history: tuple[Any, ...], step: int) -> Mapping[Any, float]:
        probability = float(np.clip(theta, 1e-9, 1.0 - 1e-9))
        return {
            (0, 0): (1.0 - probability) * (1.0 - self.mu0),
            (0, 1): (1.0 - probability) * self.mu0,
            (1, 0): probability * (1.0 - self.mu1),
            (1, 1): probability * self.mu1,
        }


@dataclass(frozen=True)
class ActionOnlyContextualBanditEnv:
    """Contextual bandit with exogenous contexts and rewards."""

    context_distributions: tuple[Mapping[int, float], ...]
    reward_probabilities: Mapping[tuple[int, int, int], float]

    def kernel(self, theta: Any, history: tuple[Any, ...], step: int) -> Mapping[Any, float]:
        probabilities = np.asarray(theta, dtype=float).reshape(-1)
        context_law = self.context_distributions[step - 1]
        kernel: dict[tuple[int, int, int], float] = {}
        for context, context_prob in context_law.items():
            action_one_prob = float(np.clip(probabilities[int(context)], 1e-9, 1.0 - 1e-9))
            for action, action_prob in ((0, 1.0 - action_one_prob), (1, action_one_prob)):
                reward_one_prob = float(self.reward_probabilities[(step, int(context), action)])
                kernel[(int(context), action, 0)] = (
                    float(context_prob) * action_prob * (1.0 - reward_one_prob)
                )
                kernel[(int(context), action, 1)] = (
                    float(context_prob) * action_prob * reward_one_prob
                )
        return kernel
