"""Exact finite-horizon replay and interventional target computations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from rl_attr.base import AdaptiveProcess, History
from rl_attr.utils import (
    as_array,
    central_difference,
    central_difference_state,
    directional_derivative,
    l2_norm,
    maybe_scalar,
    numerical_gradient,
)


@dataclass(frozen=True)
class StructuralDecomposition:
    """Breakdown of the interventional influence."""

    replay_term: float
    correction_term: float
    total: float
    centered_correction: float


@dataclass(frozen=True)
class StagewiseDecomposition:
    """Dynamic-programming objects from the appendix recursions."""

    gamma: dict[History, Any]
    continuation_values: dict[History, float]
    exact_values: dict[History, float]
    replay_values: dict[History, float]
    xi: dict[History, float]
    stagewise_expectations: dict[int, float]

    @property
    def exact_total(self) -> float:
        prefix = min(self.exact_values, key=len)
        return float(self.exact_values[prefix])


class ExactAttributionComputer:
    """Exact or near-exact small-horizon attribution calculations."""

    def __init__(
        self,
        process: AdaptiveProcess,
        epsilon_step: float = 1e-6,
        theta_step: float = 1e-6,
        sphere_resolution: int = 256,
    ) -> None:
        self.process = process
        self.epsilon_step = epsilon_step
        self.theta_step = theta_step
        self.sphere_resolution = sphere_resolution

    def state_after_history(
        self,
        history: History,
        epsilon: float = 0.0,
        perturb_t: int | None = None,
    ) -> Any:
        """Replay the learner through a fixed history."""
        theta = self.process.initial_theta
        for step, interaction in enumerate(history, start=1):
            weight = 1.0 + epsilon if perturb_t == step else 1.0
            theta = self.process.learner.update(theta, interaction, weight, step)
        return theta

    def replay_value(
        self,
        full_history: History,
        epsilon: float = 0.0,
        perturb_t: int | None = None,
    ) -> float:
        """Terminal target along a fixed realized history."""
        theta = self.state_after_history(full_history, epsilon=epsilon, perturb_t=perturb_t)
        return float(self.process.target(theta))

    def replay_effect(
        self,
        full_history: History,
        epsilon: float,
        perturb_t: int | None = None,
    ) -> float:
        """Finite replay effect."""
        baseline = self.replay_value(full_history, epsilon=0.0, perturb_t=perturb_t)
        return self.replay_value(full_history, epsilon=epsilon, perturb_t=perturb_t) - baseline

    def replay_influence(self, full_history: History, perturb_t: int | None = None) -> float:
        """Infinitesimal replay influence."""
        return float(
            central_difference(
                lambda eps: self.replay_value(full_history, epsilon=eps, perturb_t=perturb_t),
                step=self.epsilon_step,
            ),
        )

    def _kernel(
        self,
        history: History,
        epsilon: float,
        perturb_t: int,
        mode: str,
        depth: int | None = None,
    ) -> dict[Any, float]:
        step = len(history) + 1
        if mode == "baseline":
            theta = self.state_after_history(history, epsilon=0.0, perturb_t=perturb_t)
        elif mode == "perturbed":
            theta = self.state_after_history(history, epsilon=epsilon, perturb_t=perturb_t)
        elif mode == "truncated":
            if depth is None:
                msg = "Depth is required for truncated future laws."
                raise ValueError(msg)
            switch_step = perturb_t + depth
            if step <= switch_step:
                theta = self.state_after_history(history, epsilon=epsilon, perturb_t=perturb_t)
            else:
                theta = self.state_after_history(history, epsilon=0.0, perturb_t=perturb_t)
        else:
            msg = f"Unknown future-law mode: {mode}"
            raise ValueError(msg)
        return dict(self.process.env.kernel(theta, history, step))

    def future_distribution(
        self,
        prefix: History,
        epsilon: float = 0.0,
        mode: str = "perturbed",
        depth: int | None = None,
    ) -> dict[History, float]:
        """Exact continuation law under a chosen future semantic."""
        perturb_t = len(prefix)

        def recurse(history: History) -> dict[History, float]:
            if len(history) == self.process.horizon:
                return {(): 1.0}
            kernel = self._kernel(history, epsilon, perturb_t, mode, depth=depth)
            distribution: dict[History, float] = {}
            for interaction, probability in kernel.items():
                suffix_distribution = recurse(history + (interaction,))
                for suffix, suffix_probability in suffix_distribution.items():
                    distribution[(interaction,) + suffix] = float(probability) * suffix_probability
            return distribution

        return recurse(prefix)

    def interventional_value(self, prefix: History, epsilon: float) -> float:
        """Conditional interventional target."""
        perturb_t = len(prefix)
        total = 0.0
        for continuation, probability in self.future_distribution(prefix, epsilon=epsilon, mode="perturbed").items():
            total += probability * self.replay_value(prefix + continuation, epsilon=epsilon, perturb_t=perturb_t)
        return float(total)

    def interventional_effect(self, prefix: History, epsilon: float) -> float:
        """Finite interventional effect."""
        return self.interventional_value(prefix, epsilon) - self.interventional_value(prefix, 0.0)

    def interventional_influence(self, prefix: History) -> float:
        """Infinitesimal conditional interventional influence."""
        return float(
            central_difference(
                lambda eps: self.interventional_value(prefix, eps),
                step=self.epsilon_step,
            ),
        )

    def conditional_expected_replay_effect(self, prefix: History, epsilon: float) -> float:
        """Expected replay effect under the baseline future law."""
        perturb_t = len(prefix)
        total = 0.0
        for continuation, probability in self.future_distribution(prefix, epsilon=0.0, mode="baseline").items():
            total += probability * self.replay_effect(prefix + continuation, epsilon=epsilon, perturb_t=perturb_t)
        return float(total)

    def conditional_expected_replay_influence(self, prefix: History) -> float:
        """Expected replay influence under the baseline future law."""
        perturb_t = len(prefix)
        total = 0.0
        for continuation, probability in self.future_distribution(prefix, epsilon=0.0, mode="baseline").items():
            total += probability * self.replay_influence(prefix + continuation, perturb_t=perturb_t)
        return float(total)

    def truncated_value(self, prefix: History, epsilon: float, depth: int) -> float:
        """Depth-L recollection target."""
        perturb_t = len(prefix)
        total = 0.0
        for continuation, probability in self.future_distribution(
            prefix,
            epsilon=epsilon,
            mode="truncated",
            depth=depth,
        ).items():
            total += probability * self.replay_value(prefix + continuation, epsilon=epsilon, perturb_t=perturb_t)
        return float(total)

    def truncated_influence(self, prefix: History, depth: int) -> float:
        """Infinitesimal depth-L recollection influence."""
        return float(
            central_difference(
                lambda eps: self.truncated_value(prefix, eps, depth=depth),
                step=self.epsilon_step,
            ),
        )

    def slot_level_value(self, step: int, epsilon: float) -> float:
        """Unconditional slot-level objective at one perturbed round."""
        def recurse(history: History) -> float:
            if len(history) == self.process.horizon:
                return self.replay_value(history, epsilon=epsilon, perturb_t=step)
            kernel = self._kernel(history, epsilon, step, mode="perturbed")
            total = 0.0
            for interaction, probability in kernel.items():
                total += float(probability) * recurse(history + (interaction,))
            return float(total)

        return recurse(())

    def slot_level_influence(self, step: int) -> float:
        """Infinitesimal slot-level influence."""
        return float(
            central_difference(
                lambda eps: self.slot_level_value(step, eps),
                step=self.epsilon_step,
            ),
        )

    def future_law_derivative(self, prefix: History) -> dict[History, float]:
        """Derivative of the perturbed continuation law at epsilon zero."""
        plus = self.future_distribution(prefix, epsilon=self.epsilon_step, mode="perturbed")
        minus = self.future_distribution(prefix, epsilon=-self.epsilon_step, mode="perturbed")
        continuations = set(plus) | set(minus)
        return {
            continuation: (plus.get(continuation, 0.0) - minus.get(continuation, 0.0)) / (2.0 * self.epsilon_step)
            for continuation in continuations
        }

    def structural_decomposition(self, prefix: History) -> StructuralDecomposition:
        """Evaluate the structural decomposition theorem."""
        replay_term = self.conditional_expected_replay_influence(prefix)
        correction = 0.0
        centered = 0.0
        derivative = self.future_law_derivative(prefix)
        theta_after_prefix = self.state_after_history(prefix, epsilon=0.0, perturb_t=len(prefix))
        baseline_prefix_value = float(self.process.target(theta_after_prefix))
        for continuation, dot_q in derivative.items():
            baseline_terminal = self.replay_value(prefix + continuation, epsilon=0.0, perturb_t=len(prefix))
            correction += dot_q * baseline_terminal
            centered += dot_q * (baseline_terminal - baseline_prefix_value)
        total = self.interventional_influence(prefix)
        return StructuralDecomposition(
            replay_term=float(replay_term),
            correction_term=float(correction),
            total=float(total),
            centered_correction=float(centered),
        )

    def _all_baseline_histories(self, prefix: History) -> list[History]:
        histories = [prefix]
        frontier = [prefix]
        while frontier:
            current = frontier.pop()
            if len(current) == self.process.horizon:
                continue
            kernel = self._kernel(current, 0.0, len(prefix), mode="baseline")
            for interaction in kernel:
                nxt = current + (interaction,)
                histories.append(nxt)
                frontier.append(nxt)
        return sorted(set(histories), key=lambda item: (len(item), item))

    def _kernel_directional_term(
        self,
        history: History,
        interaction: Any,
        gamma: Any,
    ) -> float:
        step = len(history) + 1
        theta = self.state_after_history(history, epsilon=0.0, perturb_t=len(history))
        return float(
            directional_derivative(
                lambda trial_theta: self.process.env.kernel(maybe_scalar(trial_theta), history, step)[interaction],
                theta,
                gamma,
                step=self.theta_step,
            ),
        )

    def compute_stagewise(self, prefix: History) -> StagewiseDecomposition:
        """Compute Gamma, V, G, Xi, and replay recursions."""
        perturb_t = len(prefix)
        histories = self._all_baseline_histories(prefix)
        by_length: dict[int, list[History]] = {}
        for history in histories:
            by_length.setdefault(len(history), []).append(history)

        gamma: dict[History, Any] = {}
        for length in range(perturb_t, self.process.horizon + 1):
            for history in by_length.get(length, []):
                gamma[history] = central_difference_state(
                    lambda eps: self.state_after_history(history, epsilon=eps, perturb_t=perturb_t),
                    step=self.epsilon_step,
                )

        continuation_values: dict[History, float] = {}
        replay_values: dict[History, float] = {}
        exact_values: dict[History, float] = {}
        xi: dict[History, float] = {}

        for history in by_length.get(self.process.horizon, []):
            continuation_values[history] = self.replay_value(history, epsilon=0.0, perturb_t=perturb_t)
            replay_values[history] = self.replay_influence(history, perturb_t=perturb_t)
            exact_values[history] = replay_values[history]

        for length in range(self.process.horizon - 1, perturb_t - 1, -1):
            for history in by_length.get(length, []):
                step = len(history) + 1
                theta = self.state_after_history(history, epsilon=0.0, perturb_t=perturb_t)
                kernel = self.process.env.kernel(theta, history, step)
                continuation_values[history] = float(
                    sum(probability * continuation_values[history + (interaction,)] for interaction, probability in kernel.items()),
                )
                replay_values[history] = float(
                    sum(probability * replay_values[history + (interaction,)] for interaction, probability in kernel.items()),
                )

                correction = 0.0
                centered = 0.0
                for interaction in kernel:
                    directional_term = directional_derivative(
                        lambda trial_theta: self.process.env.kernel(maybe_scalar(trial_theta), history, step)[interaction],
                        theta,
                        gamma[history],
                        step=self.theta_step,
                    )
                    correction += directional_term * continuation_values[history + (interaction,)]
                    centered += directional_term * (
                        continuation_values[history + (interaction,)] - continuation_values[history]
                    )
                exact_values[history] = float(
                    sum(probability * exact_values[history + (interaction,)] for interaction, probability in kernel.items()) + correction,
                )
                xi[history] = float(centered)

        stagewise_expectations = {step: 0.0 for step in range(perturb_t + 1, self.process.horizon + 1)}
        baseline_distribution = self.future_distribution(prefix, epsilon=0.0, mode="baseline")
        for continuation, probability in baseline_distribution.items():
            full_history = prefix + continuation
            for step in stagewise_expectations:
                history = full_history[: step - 1]
                stagewise_expectations[step] += probability * xi[history]

        return StagewiseDecomposition(
            gamma=gamma,
            continuation_values=continuation_values,
            exact_values=exact_values,
            replay_values=replay_values,
            xi=xi,
            stagewise_expectations=stagewise_expectations,
        )

    def policy_ratio(self, prefix: History, continuation: History, epsilon: float) -> float:
        """Pathwise policy ratio for action-only environments."""
        learner = self.process.learner
        if not hasattr(learner, "action_prob"):
            msg = "Policy ratios require a learner with an action_prob method."
            raise TypeError(msg)

        ratio = 1.0
        for offset, interaction in enumerate(continuation, start=1):
            history = prefix + continuation[: offset - 1]
            step = len(history) + 1
            context, action, _reward = interaction
            baseline_theta = self.state_after_history(history, epsilon=0.0, perturb_t=len(prefix))
            perturbed_theta = self.state_after_history(history, epsilon=epsilon, perturb_t=len(prefix))
            baseline_prob = learner.action_prob(baseline_theta, context, action)
            perturbed_prob = learner.action_prob(perturbed_theta, context, action)
            ratio *= perturbed_prob / baseline_prob
        return float(ratio)

    def change_of_measure_value(self, prefix: History, epsilon: float) -> float:
        """Action-only change-of-measure expression from the theorem."""
        total = 0.0
        perturb_t = len(prefix)
        baseline_distribution = self.future_distribution(prefix, epsilon=0.0, mode="baseline")
        for continuation, probability in baseline_distribution.items():
            total += (
                probability
                * self.policy_ratio(prefix, continuation, epsilon)
                * self.replay_value(prefix + continuation, epsilon=epsilon, perturb_t=perturb_t)
            )
        return float(total)

    def tv_sensitivity(self, history: History) -> float:
        """Numerical total-variation sensitivity at one future prefix."""
        step = len(history) + 1
        theta = self.state_after_history(history, epsilon=0.0, perturb_t=len(history))
        kernel = self.process.env.kernel(theta, history, step)
        theta_arr = as_array(theta)
        gradients = []
        for interaction in kernel:
            gradients.append(
                numerical_gradient(
                    lambda trial_theta: self.process.env.kernel(maybe_scalar(trial_theta), history, step)[interaction],
                    theta_arr,
                    step=self.theta_step,
                ).reshape(-1),
            )
        if not gradients:
            return 0.0
        gradient_matrix = np.stack(gradients, axis=0)
        if gradient_matrix.shape[1] == 1:
            return float(0.5 * np.abs(gradient_matrix[:, 0]).sum())

        best = 0.0
        for angle in np.linspace(0.0, 2.0 * np.pi, num=self.sphere_resolution, endpoint=False):
            direction = np.array([np.cos(angle), np.sin(angle)], dtype=float)
            candidate = 0.5 * np.abs(gradient_matrix @ direction).sum()
            best = max(best, float(candidate))
        return best

    def adaptive_horizon_bound(self, prefix: History, depth: int) -> float:
        """General oscillation bound for the omitted truncation tail."""
        stagewise = self.compute_stagewise(prefix)
        perturb_t = len(prefix)
        baseline_distribution = self.future_distribution(prefix, epsilon=0.0, mode="baseline")
        total = 0.0
        for continuation, probability in baseline_distribution.items():
            full_history = prefix + continuation
            for step in range(perturb_t + depth + 1, self.process.horizon + 1):
                history = full_history[: step - 1]
                next_values = []
                theta = self.state_after_history(history, epsilon=0.0, perturb_t=perturb_t)
                for interaction in self.process.env.kernel(theta, history, step):
                    next_values.append(stagewise.continuation_values[history + (interaction,)])
                oscillation = max(next_values) - min(next_values)
                total += (
                    probability
                    * self.tv_sensitivity(history)
                    * l2_norm(stagewise.gamma[history])
                    * oscillation
                )
        return float(total)
