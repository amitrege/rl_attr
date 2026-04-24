"""Learner implementations used in theorem-faithful simulations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from rl_attr.utils import clone_theta, logit, maybe_scalar, sigmoid


@dataclass(frozen=True)
class FunctionalLearner:
    """Learner backed by a plain Python callable."""

    update_fn: Callable[[Any, Any, float, int], Any]
    action_prob_fn: Callable[[Any, Any, int], float] | None = None

    def update(self, theta: Any, interaction: Any, weight: float, step: int) -> Any:
        return self.update_fn(theta, interaction, weight, step)

    def action_prob(self, theta: Any, context: Any, action: int) -> float:
        if self.action_prob_fn is None:
            msg = "This learner does not expose an action policy."
            raise TypeError(msg)
        return float(self.action_prob_fn(theta, context, action))


@dataclass(frozen=True)
class MirrorDescentBanditLearner:
    """Two-arm Bernoulli bandit learner with entropic mirror descent."""

    learning_rates: Sequence[float]
    contextual: bool = False

    def _update_one_probability(
        self,
        probability: float,
        action: int,
        reward: int,
        weight: float,
        step: int,
    ) -> float:
        if reward == 0:
            return float(np.clip(probability, 1e-9, 1.0 - 1e-9))

        eta = float(self.learning_rates[step - 1])
        inv_term = (1.0 / probability) if action == 1 else (-1.0 / (1.0 - probability))
        updated_logit = logit(probability) + eta * weight * reward * inv_term
        return float(np.clip(sigmoid(updated_logit), 1e-9, 1.0 - 1e-9))

    def update(self, theta: Any, interaction: Any, weight: float, step: int) -> Any:
        if self.contextual:
            context, action, reward = interaction
            probabilities = clone_theta(theta).reshape(-1)
            probabilities[int(context)] = self._update_one_probability(
                float(probabilities[int(context)]),
                int(action),
                int(reward),
                weight,
                step,
            )
            return maybe_scalar(probabilities)

        action, reward = interaction
        return self._update_one_probability(float(theta), int(action), int(reward), weight, step)

    def action_prob(self, theta: Any, context: Any, action: int) -> float:
        if self.contextual:
            probability = float(clone_theta(theta).reshape(-1)[int(context)])
        else:
            probability = float(theta)
        return probability if int(action) == 1 else 1.0 - probability
