"""Depth-L recollection interpolation experiment."""

from __future__ import annotations

import argparse

if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parents[1]))

from experiments.common import init_plotting, make_output_dir, save_json
from rl_attr import ExactAttributionComputer, make_depth_l_case


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs", help="Base output directory.")
    args = parser.parse_args()

    case = make_depth_l_case()
    computer = ExactAttributionComputer(case.process)
    stagewise = computer.compute_stagewise(case.prefix)
    full = computer.interventional_influence(case.prefix)
    max_depth = case.process.horizon - len(case.prefix)
    depths = list(range(max_depth + 1))

    truncated = [computer.truncated_influence(case.prefix, depth=depth) for depth in depths]
    errors = [abs(full - value) for value in truncated]
    exact_tails = [
        abs(sum(value for step, value in stagewise.stagewise_expectations.items() if step > len(case.prefix) + depth))
        for depth in depths
    ]
    bounds = [computer.adaptive_horizon_bound(case.prefix, depth=depth) for depth in depths]

    out_dir = make_output_dir("depth_l_recollection", args.output_dir)
    plt = init_plotting()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(depths, truncated, marker="o", label="truncated influence", linewidth=2)
    axes[0].axhline(full, color="black", linestyle="--", label="full intervention")
    axes[0].set_title("Depth-L Interpolation")
    axes[0].set_xlabel("L")
    axes[0].set_ylabel("influence")
    axes[0].legend(fontsize=8)

    axes[1].plot(depths, errors, marker="o", label="actual error", linewidth=2)
    axes[1].plot(depths, exact_tails, marker="s", label="omitted stagewise tail", linewidth=2)
    axes[1].plot(depths, bounds, marker="^", label="oscillation bound", linewidth=2)
    axes[1].set_title("Tail Error vs Bound")
    axes[1].set_xlabel("L")
    axes[1].set_ylabel("magnitude")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "figure.png", dpi=200)

    save_json(
        out_dir / "summary.json",
        {
            "depths": depths,
            "full_intervention": full,
            "truncated_influences": truncated,
            "errors": errors,
            "exact_tails": exact_tails,
            "bounds": bounds,
        },
    )


if __name__ == "__main__":
    main()
