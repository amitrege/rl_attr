"""Positive and negative identification frontier experiments."""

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
    make_context_state_dependence_case,
    make_reward_state_dependence_case,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs", help="Base output directory.")
    args = parser.parse_args()

    epsilons = np.linspace(-0.25, 0.25, num=81)

    positive_case = make_action_only_contextual_case()
    positive_computer = ExactAttributionComputer(positive_case.process)
    direct_curve = [positive_computer.interventional_value(positive_case.prefix, float(eps)) for eps in epsilons]
    weighted_curve = [positive_computer.change_of_measure_value(positive_case.prefix, float(eps)) for eps in epsilons]

    negative_gammas = (1.0, 4.0)
    reward_cases = [make_reward_state_dependence_case(gamma) for gamma in negative_gammas]
    reward_computers = [ExactAttributionComputer(case.process) for case in reward_cases]
    context_cases = [make_context_state_dependence_case(gamma) for gamma in negative_gammas]
    context_computers = [ExactAttributionComputer(case.process) for case in context_cases]

    out_dir = make_output_dir("identification_frontier", args.output_dir)
    plt = init_plotting()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].plot(epsilons, direct_curve, label="Direct intervention", linewidth=2)
    axes[0].plot(epsilons, weighted_curve, "--", label="Change of measure", linewidth=2)
    axes[0].set_title("Action-Only Identification")
    axes[0].set_xlabel("epsilon")
    axes[0].set_ylabel("Psi_t^epsilon")
    axes[0].legend(fontsize=8)

    for gamma, case, computer in zip(negative_gammas, reward_cases, reward_computers, strict=True):
        axes[1].plot(
            epsilons,
            [computer.interventional_value(case.prefix, float(eps)) for eps in epsilons],
            label=f"gamma={gamma}",
            linewidth=2,
        )
    axes[1].set_title("Reward-State Dependence")
    axes[1].set_xlabel("epsilon")
    axes[1].legend(fontsize=8)

    for gamma, case, computer in zip(negative_gammas, context_cases, context_computers, strict=True):
        axes[2].plot(
            epsilons,
            [computer.interventional_value(case.prefix, float(eps)) for eps in epsilons],
            label=f"gamma={gamma}",
            linewidth=2,
        )
    axes[2].set_title("Context-State Dependence")
    axes[2].set_xlabel("epsilon")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "figure.png", dpi=200)

    save_json(
        out_dir / "summary.json",
        {
            "action_only_max_abs_gap": float(np.max(np.abs(np.asarray(direct_curve) - np.asarray(weighted_curve)))),
            "reward_state_influences": {
                gamma: computer.interventional_influence(case.prefix)
                for gamma, case, computer in zip(negative_gammas, reward_cases, reward_computers, strict=True)
            },
            "context_state_influences": {
                gamma: computer.interventional_influence(case.prefix)
                for gamma, case, computer in zip(negative_gammas, context_cases, context_computers, strict=True)
            },
        },
    )


if __name__ == "__main__":
    main()
