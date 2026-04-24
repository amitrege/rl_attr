"""Strong-separation bandit sweep."""

from __future__ import annotations

import argparse
import math

import numpy as np

if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parents[1]))

from experiments.common import init_plotting, make_output_dir, save_json
from rl_attr import ExactAttributionComputer, make_two_step_bandit_case


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs", help="Base output directory.")
    parser.add_argument("--grid-size", type=int, default=45, help="Sweep resolution for eta_2 and mu_0.")
    args = parser.parse_args()

    q = 0.25
    eta1 = math.log(3.0) / 4.0
    mu1 = 1.0
    eta2_values = np.linspace(1.05, 3.0, num=args.grid_size)
    mu0_values = np.linspace(0.85, 0.999, num=args.grid_size)

    flip_map = np.zeros((len(mu0_values), len(eta2_values)), dtype=int)
    example = None

    for row, mu0 in enumerate(mu0_values):
        for col, eta2 in enumerate(eta2_values):
            case = make_two_step_bandit_case(mu0=float(mu0), mu1=mu1, q=q, eta1=eta1, eta2=float(eta2))
            computer = ExactAttributionComputer(case.process)
            replay = computer.conditional_expected_replay_influence(case.prefix)
            intervention = computer.interventional_influence(case.prefix)
            if replay < 0.0 < intervention:
                flip_map[row, col] = 1
                candidate = {
                    "mu0": float(mu0),
                    "eta2": float(eta2),
                    "replay": float(replay),
                    "intervention": float(intervention),
                    "score": float(-replay),
                }
                if example is None or candidate["score"] > example["score"]:
                    example = candidate

    if example is None:
        msg = "No sign-flip point found on the chosen grid."
        raise RuntimeError(msg)

    mu0_star = example["mu0"]
    eta2_star = example["eta2"]
    replay_star = example["replay"]
    intervention_star = example["intervention"]
    case = make_two_step_bandit_case(mu0=mu0_star, mu1=mu1, q=q, eta1=eta1, eta2=eta2_star)
    computer = ExactAttributionComputer(case.process)
    outcomes = [(0, 0), (0, 1), (1, 1)]
    path_influences = {
        str(outcome): computer.replay_influence(case.prefix + (outcome,), perturb_t=1)
        for outcome in outcomes
    }
    path_probabilities = {
        str(outcome): computer.future_distribution(case.prefix, epsilon=0.0, mode="baseline").get((outcome,), 0.0)
        for outcome in outcomes
    }

    out_dir = make_output_dir("strong_separation", args.output_dir)
    plt = init_plotting()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    image = axes[0].imshow(
        flip_map,
        origin="lower",
        aspect="auto",
        extent=[eta2_values.min(), eta2_values.max(), mu0_values.min(), mu0_values.max()],
        cmap="YlOrRd",
    )
    axes[0].set_title("Replay < 0 < Intervention")
    axes[0].set_xlabel("eta_2")
    axes[0].set_ylabel("mu_0")
    fig.colorbar(image, ax=axes[0], shrink=0.8)

    axes[1].bar(
        ["Expected replay", "Intervention"],
        [replay_star, intervention_star],
        color=["#e45756", "#4c78a8"],
    )
    axes[1].axhline(0.0, color="black", linewidth=1)
    axes[1].set_title("Chosen Example: Global Sign Flip")
    axes[1].set_ylabel("influence")
    axes[1].set_xlabel(f"mu_0={mu0_star:.3f}, eta_2={eta2_star:.3f}")

    labels = list(path_influences)
    axes[2].bar(labels, [path_influences[label] for label in labels], color="#e45756")
    axes[2].axhline(0.0, color="black", linewidth=1)
    axes[2].set_title("Positive-Probability Fixed-Log Paths")
    axes[2].set_ylabel("replay influence")
    axes[2].set_xlabel("round-2 outcome")
    fig.tight_layout()
    fig.savefig(out_dir / "figure.png", dpi=200)

    save_json(
        out_dir / "summary.json",
        {
            "example": {
                "mu0": mu0_star,
                "eta2": eta2_star,
                "conditional_expected_replay": replay_star,
                "interventional_influence": intervention_star,
                "selection": "maximum negative replay magnitude over sign-flip cells",
            },
            "path_influences": path_influences,
            "path_probabilities": path_probabilities,
            "num_flip_cells": int(flip_map.sum()),
        },
    )


if __name__ == "__main__":
    main()
