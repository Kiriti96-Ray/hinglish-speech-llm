"""Evaluate a trained SwitchHyper-Ultravox checkpoint and generate router plots."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from switch_hyper_ultravox.config import SwitchHyperConfig
from switch_hyper_ultravox.data import iter_hf_hinglish_samples
from switch_hyper_ultravox.runtime import (
    evaluate_samples,
    load_ultravox_components,
    resolve_device,
    resolve_dtype,
)
from switch_hyper_ultravox.viz import plot_router_trajectory


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate saved SwitchHyper-Ultravox adapter.")
    parser.add_argument("--checkpoint", required=True, help="Directory with switch_hyper_adapter.pt")
    parser.add_argument("--dataset", default="dianavdavidson/MUCS-Hinglish")
    parser.add_argument("--split", default="test")
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--plot-dir", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_dir = Path(args.checkpoint)
    with open(ckpt_dir / "switch_hyper_config.json", "r", encoding="utf-8") as handle:
        cfg = SwitchHyperConfig(**json.load(handle))

    device = resolve_device(args.device)
    dtype = resolve_dtype(cfg.dtype, device)
    model, processor = load_ultravox_components(cfg, device=device, dtype=dtype)
    model.load_adapter(ckpt_dir, map_location=str(device))

    samples = list(
        iter_hf_hinglish_samples(
            dataset_name=args.dataset,
            split=args.split,
            tasks=["mixed_asr", "roman_asr"],
            max_samples=args.max_samples,
            max_audio_seconds=cfg.max_audio_seconds,
            streaming=True,
        )
    )
    metrics, records, alpha_viz = evaluate_samples(
        model, processor, samples, device=device, float_dtype=dtype
    )
    print("[Eval Metrics]", json.dumps(metrics, indent=2))

    out_dir = Path(args.plot_dir) if args.plot_dir else ckpt_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "eval_results.json", "w", encoding="utf-8") as handle:
        json.dump({"metrics": metrics, "samples": records}, handle, ensure_ascii=False, indent=2)
    if alpha_viz is not None:
        plot_router_trajectory(
            alpha_viz,
            out_dir / "router_trajectory.png",
            transcript=records[0]["reference"] if records else "",
        )


if __name__ == "__main__":
    main()
