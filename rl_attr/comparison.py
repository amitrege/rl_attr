"""Comparison helpers aligned with the paper's target taxonomy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rl_attr.base import History
from rl_attr.exact import ExactAttributionComputer
from rl_attr.utils import central_difference


@dataclass(frozen=True)
class TargetValue:
    """Named target or surrogate value."""

    label: str
    family: str
    value: float
    notes: str = ""


def change_of_measure_influence(
    computer: ExactAttributionComputer,
    prefix: History,
) -> float:
    """Derivative of the action-only change-of-measure representation."""
    return float(
        central_difference(
            lambda eps: computer.change_of_measure_value(prefix, eps),
            step=computer.epsilon_step,
        ),
    )


def target_family_values(
    computer: ExactAttributionComputer,
    prefix: History,
    local_depths: tuple[int, ...] = (1, 2),
    include_action_only: bool = False,
) -> list[TargetValue]:
    """Compute a small comparison set of target-family values."""
    values = [
        TargetValue(
            label="Full intervention",
            family="global/full recollection",
            value=computer.interventional_influence(prefix),
            notes="canonical target",
        ),
        TargetValue(
            label="Expected replay",
            family="replay-side",
            value=computer.conditional_expected_replay_influence(prefix),
            notes="frozen future law",
        ),
    ]

    max_depth = computer.process.horizon - len(prefix)
    for depth in local_depths:
        if 0 < depth <= max_depth:
            values.append(
                TargetValue(
                    label=f"Depth-{depth}",
                    family="local/truncated recollection",
                    value=computer.truncated_influence(prefix, depth=depth),
                    notes="principled local approximation",
                ),
            )

    if include_action_only:
        values.append(
            TargetValue(
                label="Action-only CoM",
                family="identified full target",
                value=change_of_measure_influence(computer, prefix),
                notes="change-of-measure representation",
            ),
        )

    return values


def pairwise_errors_against_full(values: list[TargetValue]) -> dict[str, float]:
    """Absolute errors against the full interventional target."""
    reference = next(value for value in values if value.label == "Full intervention").value
    return {
        value.label: abs(reference - value.value)
        for value in values
        if value.label != "Full intervention"
    }


def replay_observable_signature(
    computer: ExactAttributionComputer,
    prefix: History,
    epsilon_grid: tuple[float, ...],
) -> dict[str, Any]:
    """Summary of replay-side objects visible at a realized prefix."""
    baseline_future = computer.future_distribution(prefix, epsilon=0.0, mode="baseline")
    path_curves = {
        str(continuation): [
            computer.replay_value(prefix + continuation, epsilon=epsilon, perturb_t=len(prefix))
            for epsilon in epsilon_grid
        ]
        for continuation in sorted(baseline_future)
    }
    return {
        "baseline_future": {str(continuation): probability for continuation, probability in baseline_future.items()},
        "path_curves": path_curves,
        "expected_replay_influence": computer.conditional_expected_replay_influence(prefix),
    }
