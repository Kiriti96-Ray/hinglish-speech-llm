"""Zero-shot Hinglish diagnostic script for fixie-ai/ultravox-v0_5-llama-3_2-1b."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from switch_hyper_ultravox.config import ArchMode, SwitchHyperConfig
from switch_hyper_ultravox.data import iter_hf_hinglish_samples
from switch_hyper_ultravox.runtime import (
    evaluate_samples,
    load_ultravox_components,
    resolve_device,
    resolve_dtype,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark zero-shot Ultravox on Hinglish.")
    parser.add_argument("--model-id", default="fixie-ai/ultravox-v0_5-llama-3_2-1b")
    parser.add_argument("--dataset", default="dianavdavidson/MUCS-Hinglish")
    parser.add_argument("--split", default="test")
    parser.add_argument("--max-samples", type=int, default=30)
    parser.add_argument("--max-audio-seconds", type=float, default=12.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--out", default="runs/diagnostic_zero_shot.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype, device)
    cfg = SwitchHyperConfig(
        model_id=args.model_id,
        arch_mode=ArchMode.ZERO_SHOT.value,
        dtype=args.dtype,
        device=args.device,
    )
    print(f"[Diagnostic] Loading {args.model_id} on {device} ({dtype})...")
    model, processor = load_ultravox_components(cfg, device=device, dtype=dtype)

    samples = list(
        iter_hf_hinglish_samples(
            dataset_name=args.dataset,
            split=args.split,
            tasks=["mixed_asr", "roman_asr"],
            max_samples=args.max_samples,
            max_audio_seconds=args.max_audio_seconds,
            streaming=True,
        )
    )
    print(f"[Diagnostic] Loaded {len(samples)} clips from {args.dataset}:{args.split}")
    metrics, records, _ = evaluate_samples(
        model, processor, samples, device=device, float_dtype=dtype
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump({"metrics": metrics, "samples": records}, handle, ensure_ascii=False, indent=2)

    print("[Diagnostic Metrics]", json.dumps(metrics, indent=2))
    print(f"[Diagnostic] Saved detailed predictions to {out_path}")


if __name__ == "__main__":
    main()
