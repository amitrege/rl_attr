"""Structural decomposition and stagewise gap experiment."""

from __future__ import annotations

import argparse

if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parents[1]))

from experiments.common import init_plotting, make_output_dir, save_json
from rl_attr import ExactAttributionComputer, make_structural_gap_case


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs", help="Base output directory.")
    args = parser.parse_args()

    case = make_structural_gap_case()
    computer = ExactAttributionComputer(case.process)
    decomposition = computer.structural_decomposition(case.prefix)
    stagewise = computer.compute_stagewise(case.prefix)

    out_dir = make_output_dir("structural_gap", args.output_dir)
    plt = init_plotting()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(
        ["Replay", "Correction", "Total"],
        [decomposition.replay_term, decomposition.correction_term, decomposition.total],
        color=["#4c78a8", "#e45756", "#72b7b2"],
    )
    axes[0].set_title("Structural Decomposition")
    axes[0].set_ylabel("influence")

    steps = sorted(stagewise.stagewise_expectations)
    values = [stagewise.stagewise_expectations[step] for step in steps]
    axes[1].bar([str(step) for step in steps], values, color="#54a24b")
    axes[1].set_title("Stagewise Gap Terms")
    axes[1].set_xlabel("future step")
    axes[1].set_ylabel("E[Xi_s | prefix]")
    fig.tight_layout()
    fig.savefig(out_dir / "figure.png", dpi=200)

    save_json(
        out_dir / "summary.json",
        {
            "case": case.name,
            "replay_term": decomposition.replay_term,
            "correction_term": decomposition.correction_term,
            "centered_correction": decomposition.centered_correction,
            "interventional_total": decomposition.total,
            "stagewise_expectations": stagewise.stagewise_expectations,
            "stagewise_sum": float(sum(stagewise.stagewise_expectations.values())),
        },
    )


if __name__ == "__main__":
    main()
