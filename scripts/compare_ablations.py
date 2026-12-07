"""Aggregate final evaluation metrics across ablation runs and plot comparison bars."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from switch_hyper_ultravox.viz import plot_ablation_comparison


def aggregate_ablation_runs(
    run_dirs: dict[str, Path],
    summary_json: Path,
    plot_path: Path,
) -> dict[str, dict[str, float]]:
    """Collect best/final metrics per mode, save summary JSON, and render bar plot."""
    results: dict[str, dict[str, float]] = {}
    for label, run_dir in run_dirs.items():
        eval_file = run_dir / "best_eval.json"
        if not eval_file.exists():
            eval_file = run_dir / "final_eval.json"
        if not eval_file.exists():
            continue
        with open(eval_file, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        results[label] = {k: float(v) for k, v in payload.get("metrics", {}).items()}

    if not results:
        raise FileNotFoundError("No final_eval.json files found in requested run_dirs.")

    summary_json.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_json, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    plot_ablation_comparison(
        results,
        plot_path,
        metrics=("wer", "cer", "switch_boundary_acc", "english_term_recall"),
    )
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare SwitchHyper ablation runs.")
    parser.add_argument(
        "--runs-root",
        default="runs",
        help="Root directory containing abl_static_lora, abl_utterance_zipper, abl_switch_hyper.",
    )
    parser.add_argument("--out-json", default="runs/ablation_summary.json")
    parser.add_argument("--out-plot", default="runs/ablation_comparison.png")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.runs_root)
    run_dirs = {
        "Static LoRA (r=24)": root / "abl_static_lora",
        "Utterance Zipper-LoRA": root / "abl_utterance_zipper",
        "SwitchHyper (Ours)": root / "abl_switch_hyper",
    }
    results = aggregate_ablation_runs(
        run_dirs=run_dirs,
        summary_json=Path(args.out_json),
        plot_path=Path(args.out_plot),
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
