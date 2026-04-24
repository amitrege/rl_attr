"""Cross-target comparison aligned with the paper's taxonomy."""

from __future__ import annotations

import argparse

import numpy as np

if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parents[1]))

from experiments.common import init_plotting, make_output_dir, save_json
from rl_attr import (
    ExactAttributionComputer,
    make_action_only_contextual_case,
    make_depth_l_case,
    make_exogenous_reduction_case,
    make_reward_state_dependence_case,
    pairwise_errors_against_full,
    replay_observable_signature,
    target_family_values,
)


COLOR_MAP = {
    "Full intervention": "#4c78a8",
    "Expected replay": "#e45756",
    "Depth-1": "#54a24b",
    "Depth-2": "#72b7b2",
    "Depth-3": "#f58518",
    "Depth-4": "#ff9da6",
    "Action-only CoM": "#9d755d",
}


def _values_to_dict(values):
    return {value.label: value.value for value in values}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs", help="Base output directory.")
    args = parser.parse_args()

    exogenous_case = make_exogenous_reduction_case()
    exogenous_computer = ExactAttributionComputer(exogenous_case.process)
    exogenous_values = target_family_values(
        exogenous_computer,
        exogenous_case.prefix,
        local_depths=(1, 2),
    )

    adaptive_case = make_depth_l_case()
    adaptive_computer = ExactAttributionComputer(adaptive_case.process)
    adaptive_values = target_family_values(
        adaptive_computer,
        adaptive_case.prefix,
        local_depths=(1, 2, 3, 4),
    )

    action_case = make_action_only_contextual_case()
    action_computer = ExactAttributionComputer(action_case.process)
    action_values = target_family_values(
        action_computer,
        action_case.prefix,
        local_depths=(1, 2),
        include_action_only=True,
    )

    negative_gammas = (1.0, 4.0)
    negative_cases = [make_reward_state_dependence_case(gamma) for gamma in negative_gammas]
    negative_computers = [ExactAttributionComputer(case.process) for case in negative_cases]
    epsilon_grid = tuple(np.linspace(-0.25, 0.25, num=11))
    negative_signatures = {
        gamma: replay_observable_signature(computer, case.prefix, epsilon_grid)
        for gamma, case, computer in zip(negative_gammas, negative_cases, negative_computers, strict=True)
    }

    out_dir = make_output_dir("taxonomy_comparison", args.output_dir)
    plt = init_plotting()
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    for axis, title, values in (
        (axes[0, 0], "Exogenous Limit", exogenous_values),
        (axes[0, 1], "Adaptive Gap + Local Targets", adaptive_values),
        (axes[1, 0], "Action-Only Identification", action_values),
    ):
        labels = [value.label for value in values]
        heights = [value.value for value in values]
        colors = [COLOR_MAP.get(label, "#bab0ac") for label in labels]
        axis.bar(labels, heights, color=colors)
        axis.axhline(0.0, color="black", linewidth=1)
        axis.set_title(title)
        axis.set_ylabel("influence")
        axis.tick_params(axis="x", rotation=20)

    width = 0.35
    x_locations = np.arange(len(negative_gammas))
    replay_values = [
        negative_signatures[gamma]["expected_replay_influence"]
        for gamma in negative_gammas
    ]
    full_values = [
        computer.interventional_influence(case.prefix)
        for case, computer in zip(negative_cases, negative_computers, strict=True)
    ]
    axes[1, 1].bar(x_locations - width / 2, replay_values, width=width, color=COLOR_MAP["Expected replay"], label="Replay-side observable")
    axes[1, 1].bar(x_locations + width / 2, full_values, width=width, color=COLOR_MAP["Full intervention"], label="Full intervention")
    axes[1, 1].scatter(
        x_locations - width / 2,
        replay_values,
        color=COLOR_MAP["Expected replay"],
        edgecolors="black",
        linewidths=0.6,
        s=60,
        zorder=3,
    )
    axes[1, 1].set_xticks(x_locations, [f"gamma={gamma}" for gamma in negative_gammas])
    axes[1, 1].axhline(0.0, color="black", linewidth=1)
    axes[1, 1].set_title("Non-Identification Frontier")
    axes[1, 1].set_ylabel("influence")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].text(
        0.5,
        0.94,
        "same replay-side signature, different full target",
        ha="center",
        va="top",
        transform=axes[1, 1].transAxes,
        fontsize=9,
    )

    fig.tight_layout()
    fig.savefig(out_dir / "figure.png", dpi=220)

    all_rows = {
        "exogenous_limit": _values_to_dict(exogenous_values),
        "adaptive_gap": _values_to_dict(adaptive_values),
        "action_only": _values_to_dict(action_values),
        "nonidentification_reward_state": {
            f"gamma={gamma}": {
                "replay_side_observable": negative_signatures[gamma]["expected_replay_influence"],
                "full_intervention": computer.interventional_influence(case.prefix),
            }
            for gamma, case, computer in zip(negative_gammas, negative_cases, negative_computers, strict=True)
        },
    }

    save_json(
        out_dir / "summary.json",
        {
            "comparison_values": all_rows,
            "errors_against_full": {
                "exogenous_limit": pairwise_errors_against_full(exogenous_values),
                "adaptive_gap": pairwise_errors_against_full(adaptive_values),
                "action_only": pairwise_errors_against_full(action_values),
            },
            "nonidentification_replay_signatures": negative_signatures,
        },
    )


if __name__ == "__main__":
    main()
