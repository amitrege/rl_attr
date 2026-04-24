"""Exogenous reduction sanity check."""

from __future__ import annotations

import argparse

import numpy as np

if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parents[1]))

from experiments.common import init_plotting, make_output_dir, save_json
from rl_attr import ExactAttributionComputer, make_exogenous_reduction_case


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs", help="Base output directory.")
    args = parser.parse_args()

    case = make_exogenous_reduction_case()
    computer = ExactAttributionComputer(case.process)
    epsilons = np.linspace(-0.8, 0.8, num=41)
    replay_curve = [computer.conditional_expected_replay_effect(case.prefix, float(eps)) for eps in epsilons]
    intervention_curve = [computer.interventional_effect(case.prefix, float(eps)) for eps in epsilons]
    replay_influence = computer.conditional_expected_replay_influence(case.prefix)
    intervention_influence = computer.interventional_influence(case.prefix)

    out_dir = make_output_dir("exogenous_reduction", args.output_dir)
    plt = init_plotting()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epsilons, replay_curve, label="Expected replay", linewidth=2)
    axes[0].plot(epsilons, intervention_curve, "--", label="Intervention", linewidth=2)
    axes[0].set_title("Finite Effects")
    axes[0].set_xlabel("epsilon")
    axes[0].set_ylabel("delta")
    axes[0].legend()

    axes[1].bar(["Replay", "Intervention"], [replay_influence, intervention_influence], color=["#4c78a8", "#f58518"])
    axes[1].set_title("Infinitesimal Influence")
    axes[1].set_ylabel("influence")
    fig.tight_layout()
    fig.savefig(out_dir / "figure.png", dpi=200)

    save_json(
        out_dir / "summary.json",
        {
            "case": case.name,
            "replay_influence": replay_influence,
            "interventional_influence": intervention_influence,
            "max_abs_curve_gap": float(np.max(np.abs(np.asarray(replay_curve) - np.asarray(intervention_curve)))),
        },
    )


if __name__ == "__main__":
    main()
