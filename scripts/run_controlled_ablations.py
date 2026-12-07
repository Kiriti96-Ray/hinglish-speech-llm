"""Run matched-compute controlled ablations (Static LoRA vs Zipper-LoRA vs SwitchHyper)."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from compare_ablations import aggregate_ablation_runs
from switch_hyper_ultravox.config import ArchMode, SwitchHyperConfig
from switch_hyper_ultravox.data import iter_hf_hinglish_samples
from switch_hyper_ultravox.runtime import load_ultravox_components, resolve_device, resolve_dtype, seed_everything
from train import _load_training_samples, train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run matched controlled ablations on Mac GPU.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "ablation_base.yaml"))
    parser.add_argument("--runs-root", default=str(ROOT / "runs"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_cfg = SwitchHyperConfig.from_yaml(args.config)
    runs_root = Path(args.runs_root)

    # Stream the exact train/eval splits once so all three architectures see identical audio.
    seed_everything(base_cfg.seed)
    train_samples = _load_training_samples(base_cfg)
    eval_samples = list(
        iter_hf_hinglish_samples(
            dataset_name=base_cfg.eval_dataset,
            split=base_cfg.eval_split,
            tasks=["mixed_asr"],
            max_samples=base_cfg.max_eval_samples,
            max_audio_seconds=base_cfg.max_audio_seconds,
            streaming=base_cfg.streaming,
            seed=base_cfg.seed + 99,
            shuffle_buffer=0,
        )
    )
    print(f"[Ablations] Shared splits ready: train={len(train_samples)}, eval={len(eval_samples)}")

    # Parameter-matched specs: Static LoRA uses rank=24 (1*24) vs 3 subspaces * rank=8 (24).
    specs = [
        ("Static LoRA (r=24)", ArchMode.STATIC_LORA.value, 24, 48.0, "abl_static_lora"),
        ("Utterance Zipper-LoRA", ArchMode.UTTERANCE_ZIPPER.value, 8, 16.0, "abl_utterance_zipper"),
        ("SwitchHyper (Ours)", ArchMode.SWITCH_HYPER.value, 8, 16.0, "abl_switch_hyper"),
    ]

    run_dirs: dict[str, Path] = {}
    for label, mode, rank, alpha, folder in specs:
        cfg = SwitchHyperConfig(**base_cfg.to_dict())
        cfg.arch_mode = mode
        cfg.lora_rank = rank
        cfg.lora_alpha = alpha
        cfg.output_dir = str(runs_root / folder)
        cfg.tensorboard_dir = str(runs_root / "tb" / folder)
        cfg.experiment_name = folder

        seed_everything(cfg.seed)
        device = resolve_device(cfg.device)
        dtype = resolve_dtype(cfg.dtype, device)
        print(f"\n[Ablations] Starting {label} ({mode}, rank={rank}) on {device} ({dtype})")

        model, processor = load_ultravox_components(cfg, device=device, dtype=dtype)
        metrics = train_model(cfg, model, processor, train_samples, eval_samples, device=device)
        print(f"[Ablations] Finished {label}:", json.dumps(metrics))
        run_dirs[label] = Path(cfg.output_dir)

        del model, processor
        gc.collect()
        if device.type == "mps" and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()

    summary = aggregate_ablation_runs(
        run_dirs=run_dirs,
        summary_json=runs_root / "ablation_summary.json",
        plot_path=runs_root / "ablation_comparison.png",
    )
    print("\n[Ablations Complete] Summary:\n" + json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
