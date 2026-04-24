"""Replay-oracle insufficiency construction."""

from __future__ import annotations

import argparse

import numpy as np

if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parents[1]))

from experiments.common import init_plotting, make_output_dir, save_json
from rl_attr import ExactAttributionComputer, make_replay_oracle_case


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs", help="Base output directory.")
    args = parser.parse_args()

    gammas = (1.0, 4.0)
    epsilons = np.linspace(-0.9, 0.9, num=200)
    cases = [make_replay_oracle_case(gamma) for gamma in gammas]
    computers = [ExactAttributionComputer(case.process) for case in cases]

    replay_curves = {
        gamma: {
            "c0": [computer.replay_value(case.prefix + (0,), epsilon=float(eps), perturb_t=1) for eps in epsilons],
            "c1": [computer.replay_value(case.prefix + (1,), epsilon=float(eps), perturb_t=1) for eps in epsilons],
        }
        for gamma, case, computer in zip(gammas, cases, computers, strict=True)
    }
    intervention_curves = {
        gamma: [computer.interventional_value(case.prefix, float(eps)) for eps in epsilons]
        for gamma, case, computer in zip(gammas, cases, computers, strict=True)
    }

    out_dir = make_output_dir("replay_oracle_insufficiency", args.output_dir)
    plt = init_plotting()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for gamma in gammas:
        axes[0].plot(epsilons, replay_curves[gamma]["c0"], label=f"gamma={gamma}, c=0", linewidth=2)
        axes[0].plot(epsilons, replay_curves[gamma]["c1"], "--", label=f"gamma={gamma}, c=1", linewidth=2)
    axes[0].set_title("Replay Oracle Curves")
    axes[0].set_xlabel("epsilon")
    axes[0].set_ylabel("fixed-log target")
    axes[0].legend(fontsize=8)

    for gamma in gammas:
        axes[1].plot(epsilons, intervention_curves[gamma], label=f"gamma={gamma}", linewidth=2)
    axes[1].set_title("Interventional Curves")
    axes[1].set_xlabel("epsilon")
    axes[1].set_ylabel("Psi_t^epsilon")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "figure.png", dpi=200)

    save_json(
        out_dir / "summary.json",
        {
            "gammas": gammas,
            "interventional_influences": {
                gamma: computer.interventional_influence(case.prefix)
                for gamma, case, computer in zip(gammas, cases, computers, strict=True)
            },
            "replay_influences": {
                gamma: computer.conditional_expected_replay_influence(case.prefix)
                for gamma, case, computer in zip(gammas, cases, computers, strict=True)
            },
        },
    )


if __name__ == "__main__":
    main()
