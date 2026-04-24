"""Stable small-step replay approximation experiment."""

from __future__ import annotations

import argparse

import numpy as np

if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parents[1]))

from experiments.common import init_plotting, make_output_dir, save_json
from rl_attr import ExactAttributionComputer, make_multistep_bandit_case


def _min_baseline_policy(computer: ExactAttributionComputer, prefix: tuple[tuple[int, int], ...]) -> float:
    distribution = computer.future_distribution(prefix, epsilon=0.0, mode="baseline")
    min_prob = 1.0
    for continuation in distribution:
        full_history = prefix + continuation
        for length in range(len(prefix), len(full_history) + 1):
            probability = float(computer.state_after_history(full_history[:length], epsilon=0.0, perturb_t=len(prefix)))
            min_prob = min(min_prob, probability, 1.0 - probability)
    return min_prob


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs", help="Base output directory.")
    parser.add_argument("--eta-min", type=float, default=1e-3, help="Minimum step size.")
    parser.add_argument("--eta-max", type=float, default=5e-2, help="Maximum step size.")
    parser.add_argument("--num-points", type=int, default=12, help="Number of step sizes.")
    args = parser.parse_args()

    eta_values = np.logspace(np.log10(args.eta_min), np.log10(args.eta_max), num=args.num_points)
    gaps = []
    bounds = []
    for eta in eta_values:
        case = make_multistep_bandit_case(
            mu0=0.25,
            mu1=0.75,
            q=0.5,
            etas=(float(eta),) * 5,
            name=f"stable-small-step-{eta:.5f}",
        )
        computer = ExactAttributionComputer(case.process)
        gap = abs(
            computer.interventional_influence(case.prefix)
            - computer.conditional_expected_replay_influence(case.prefix)
        )
        c_value = _min_baseline_policy(computer, case.prefix)
        bound = ((case.process.horizon - len(case.prefix)) / (16.0 * c_value**3)) * eta * (
            (case.process.horizon - len(case.prefix)) * eta
        )
        gaps.append(gap)
        bounds.append(bound)

    slope = float(np.polyfit(np.log(eta_values), np.log(np.asarray(gaps) + 1e-18), deg=1)[0])
    max_ratio = float(np.max(np.asarray(gaps) / np.asarray(bounds)))
    out_dir = make_output_dir("stable_small_step", args.output_dir)
    plt = init_plotting()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.loglog(eta_values, gaps, marker="o", label="exact gap", linewidth=2)
    ax.loglog(eta_values, bounds, marker="s", label="theorem bound", linewidth=2)
    ax.loglog(eta_values, gaps[0] * (eta_values / eta_values[0]) ** 2, ":", label="slope 2 reference", linewidth=2)
    ax.set_xlabel("eta")
    ax.set_ylabel("magnitude")
    ax.set_title("Stable Small-Step Regime")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "figure.png", dpi=200)

    save_json(
        out_dir / "summary.json",
        {
            "eta_values": eta_values.tolist(),
            "gaps": gaps,
            "bounds": bounds,
            "log_log_slope": slope,
            "max_gap_over_bound_ratio": max_ratio,
        },
    )


if __name__ == "__main__":
    main()
