"""MPS-friendly training script for SwitchHyper-Ultravox and all baselines."""

from __future__ import annotations

import argparse
import json
import math
import socket
import subprocess
import sys
from pathlib import Path
from typing import Optional

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from switch_hyper_ultravox.config import ArchMode, SwitchHyperConfig
from switch_hyper_ultravox.data import HinglishCollator, HinglishSample, iter_hf_hinglish_samples
from switch_hyper_ultravox.runtime import (
    evaluate_samples,
    load_ultravox_components,
    move_batch_to_device,
    resolve_device,
    resolve_dtype,
    seed_everything,
)
from switch_hyper_ultravox.viz import build_router_figure, plot_router_trajectory


def _build_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _load_training_samples(cfg: SwitchHyperConfig) -> list[HinglishSample]:
    samples = list(
        iter_hf_hinglish_samples(
            dataset_name=cfg.train_dataset,
            split=cfg.train_split,
            tasks=cfg.tasks,
            max_samples=cfg.max_train_samples,
            max_audio_seconds=cfg.max_audio_seconds,
            streaming=cfg.streaming,
            seed=cfg.seed,
            shuffle_buffer=cfg.shuffle_buffer,
        )
    )
    if cfg.extra_train_dataset and cfg.extra_train_samples > 0:
        extra = list(
            iter_hf_hinglish_samples(
                dataset_name=cfg.extra_train_dataset,
                split=cfg.train_split,
                tasks=cfg.tasks,
                max_samples=cfg.extra_train_samples,
                max_audio_seconds=cfg.max_audio_seconds,
                streaming=cfg.streaming,
                seed=cfg.seed + 1,
                shuffle_buffer=cfg.shuffle_buffer,
            )
        )
        samples.extend(extra)
    return samples


def _build_optimizer(cfg: SwitchHyperConfig, model) -> tuple[torch.optim.Optimizer, list[torch.nn.Parameter]]:
    """Use differential learning rates for multimodal projector vs. LoRA/router modules."""
    projector_params: list[torch.nn.Parameter] = []
    adapter_params: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "multi_modal_projector" in name:
            projector_params.append(param)
        else:
            adapter_params.append(param)

    param_groups = []
    if adapter_params:
        param_groups.append({"params": adapter_params, "lr": cfg.learning_rate})
    if projector_params:
        param_groups.append(
            {"params": projector_params, "lr": cfg.learning_rate * cfg.projector_lr_mult}
        )
    if not param_groups:
        raise ValueError(f"No trainable parameters found for arch_mode={cfg.arch_mode}")
    optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)
    return optimizer, adapter_params + projector_params


def train_model(
    cfg: SwitchHyperConfig,
    model,
    processor,
    train_samples: list[HinglishSample],
    eval_samples: list[HinglishSample],
    device: torch.device,
) -> dict[str, float]:
    """Run gradient-accumulated training loop on MPS/CUDA/CPU and save best adapter."""
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.json", "w", encoding="utf-8") as handle:
        json.dump(cfg.to_dict(), handle, indent=2)

    if cfg.resume_from:
        print(f"[Resume] Loading adapter weights from {cfg.resume_from}")
        model.load_adapter(cfg.resume_from, map_location=str(device))

    optimizer, params = _build_optimizer(cfg, model)
    batches_per_epoch = max(1, math.ceil(len(train_samples) / cfg.batch_size))
    total_opt_steps = max(1, (batches_per_epoch * cfg.num_epochs) // max(1, cfg.grad_accum_steps))
    scheduler = _build_cosine_scheduler(
        optimizer,
        total_steps=total_opt_steps,
        warmup_steps=max(1, int(total_opt_steps * cfg.warmup_ratio)),
    )

    collator = HinglishCollator(processor)
    model_dtype = next(model.parameters()).dtype
    best_wer = float("inf")
    global_micro_step = 0
    history: list[dict[str, float]] = []

    writer = None
    if cfg.tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        tb_dir = Path(cfg.tensorboard_dir) if cfg.tensorboard_dir else out_dir / "tb"
        tb_dir.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(log_dir=str(tb_dir))
        print(f"[TensorBoard] Writing live events to {tb_dir}")

    summary = model.parameter_summary()
    print(
        f"[Train] Mode={cfg.arch_mode} | Trainable={summary['trainable']:,} / "
        f"Total={summary['total']:,} | Samples={len(train_samples)}"
    )

    try:
        for epoch in range(cfg.num_epochs):
            model.train()
            perm = torch.randperm(len(train_samples)).tolist()
            for start in range(0, len(perm), cfg.batch_size):
                batch_items = [train_samples[idx] for idx in perm[start : start + cfg.batch_size]]
                batch = move_batch_to_device(collator(batch_items), device, float_dtype=model_dtype)

                _, breakdown = model(**batch)
                if breakdown is None:
                    continue
                loss = breakdown.total / max(1, cfg.grad_accum_steps)
                loss.backward()
                global_micro_step += 1

                if global_micro_step % cfg.grad_accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                if global_micro_step % cfg.log_every == 0:
                    entry = {
                        "epoch": float(epoch + 1),
                        "step": float(global_micro_step),
                        "loss": float(breakdown.total.item()),
                        "lm_loss": float(breakdown.lm_loss.item()),
                        "ortho_loss": float(breakdown.ortho_loss.item()),
                        "route_loss": float(breakdown.route_loss.item()),
                        "balance_loss": float(breakdown.balance_loss.item()),
                        "lr": float(optimizer.param_groups[0]["lr"]),
                    }
                    history.append(entry)
                    print(
                        f"epoch={epoch+1} step={global_micro_step} "
                        f"total={entry['loss']:.4f} lm={entry['lm_loss']:.4f} "
                        f"route={entry['route_loss']:.4f} ortho={entry['ortho_loss']:.4f}"
                    )
                    if writer is not None:
                        writer.add_scalar("train/total_loss", entry["loss"], global_micro_step)
                        writer.add_scalar("train/lm_loss", entry["lm_loss"], global_micro_step)
                        writer.add_scalar("train/ortho_loss", entry["ortho_loss"], global_micro_step)
                        writer.add_scalar("train/route_loss", entry["route_loss"], global_micro_step)
                        writer.add_scalar("train/balance_loss", entry["balance_loss"], global_micro_step)
                        writer.add_scalar("train/lr", entry["lr"], global_micro_step)
                        if model._last_audio_alpha is not None:
                            mean_alpha = model._last_audio_alpha.detach().float().mean(dim=(0, 1))
                            writer.add_scalar("router/audio_shared_mean", float(mean_alpha[0]), global_micro_step)
                            writer.add_scalar("router/audio_hindi_mean", float(mean_alpha[1]), global_micro_step)
                            writer.add_scalar("router/audio_english_mean", float(mean_alpha[2]), global_micro_step)
                        writer.flush()

                if eval_samples and global_micro_step % cfg.eval_every == 0:
                    metrics, records, alpha_viz = evaluate_samples(
                        model, processor, eval_samples, device, float_dtype=model_dtype
                    )
                    print("[Eval]", json.dumps(metrics))
                    if writer is not None:
                        for mk, mv in metrics.items():
                            if mk != "num_samples":
                                writer.add_scalar(f"eval/{mk}", mv, global_micro_step)
                        if alpha_viz is not None:
                            import matplotlib.pyplot as plt

                            fig = build_router_figure(alpha_viz, title=f"Router Step {global_micro_step}")
                            writer.add_figure("router/trajectory", fig, global_micro_step)
                            plt.close(fig)
                        writer.flush()
                    if metrics["wer"] < best_wer:
                        best_wer = metrics["wer"]
                        model.save_adapter(out_dir / "best")
                        with open(out_dir / "best_eval.json", "w", encoding="utf-8") as handle:
                            json.dump(
                                {"step": global_micro_step, "metrics": metrics, "samples": records},
                                handle,
                                ensure_ascii=False,
                                indent=2,
                            )
                        if alpha_viz is not None:
                            plot_router_trajectory(alpha_viz, out_dir / "best" / "router_sample.png")
                    model.train()

        if global_micro_step > 0 and global_micro_step % cfg.grad_accum_steps != 0:
            torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        # Final checkpoint & evaluation
        model.save_adapter(out_dir / "final")
        final_metrics: dict[str, float] = {}
        if eval_samples:
            final_metrics, records, alpha_viz = evaluate_samples(
                model, processor, eval_samples, device, float_dtype=model_dtype
            )
            with open(out_dir / "final_eval.json", "w", encoding="utf-8") as handle:
                json.dump({"metrics": final_metrics, "samples": records}, handle, ensure_ascii=False, indent=2)
            if alpha_viz is not None:
                plot_router_trajectory(alpha_viz, out_dir / "router_final.png")
            if writer is not None:
                for mk, mv in final_metrics.items():
                    if mk != "num_samples":
                        writer.add_scalar(f"eval/{mk}", mv, global_micro_step)
                if alpha_viz is not None:
                    import matplotlib.pyplot as plt

                    fig = build_router_figure(
                        alpha_viz,
                        title="Final Router Trajectory",
                        transcript=records[0]["reference"] if records else "",
                    )
                    writer.add_figure("router/trajectory_final", fig, global_micro_step)
                    plt.close(fig)
                writer.flush()
            if final_metrics["wer"] <= best_wer:
                model.save_adapter(out_dir / "best")
                with open(out_dir / "best_eval.json", "w", encoding="utf-8") as handle:
                    json.dump(
                        {"step": global_micro_step, "metrics": final_metrics, "samples": records},
                        handle,
                        ensure_ascii=False,
                        indent=2,
                    )

        with open(out_dir / "history.json", "w", encoding="utf-8") as handle:
            json.dump(history, handle, indent=2)
    finally:
        if writer is not None:
            writer.close()

    if device.type == "mps" and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()

    return final_metrics


def _maybe_start_tensorboard(tb_dir: Path, port: int = 6006) -> None:
    """Start a detached TensorBoard server if the requested port is not already bound."""
    tb_dir.mkdir(parents=True, exist_ok=True)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if sock.connect_ex(("127.0.0.1", port)) == 0:
            print(f"[TensorBoard] Already serving on http://localhost:{port}")
            return
    subprocess.Popen(
        [
            sys.executable,
            "-m",
            "tensorboard.main",
            "--logdir",
            str(tb_dir),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--reload_interval",
            "5",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    print(f"[TensorBoard] Launched live dashboard at http://localhost:{port} (logdir={tb_dir})")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SwitchHyper-Ultravox on Hinglish.")
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    parser.add_argument(
        "--arch-mode",
        choices=[m.value for m in ArchMode],
        default=None,
        help="Optional override for arch_mode ablation.",
    )
    parser.add_argument("--output-dir", default=None, help="Optional override for output_dir.")
    parser.add_argument("--resume-from", default=None, help="Optional adapter checkpoint dir to resume.")
    parser.add_argument(
        "--launch-tensorboard",
        action="store_true",
        help="Automatically start a background TensorBoard server during training.",
    )
    parser.add_argument("--tb-port", type=int, default=6006, help="TensorBoard server port.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = SwitchHyperConfig.from_yaml(args.config)
    if args.arch_mode is not None:
        cfg.arch_mode = args.arch_mode
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.resume_from is not None:
        cfg.resume_from = args.resume_from

    if args.launch_tensorboard and cfg.tensorboard:
        tb_dir = Path(cfg.tensorboard_dir) if cfg.tensorboard_dir else Path(cfg.output_dir) / "tb"
        _maybe_start_tensorboard(tb_dir, port=args.tb_port)

    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)
    dtype = resolve_dtype(cfg.dtype, device)
    print(f"[Device] Running on {device} ({dtype})")

    model, processor = load_ultravox_components(cfg, device=device, dtype=dtype)
    train_samples = _load_training_samples(cfg)
    eval_samples = list(
        iter_hf_hinglish_samples(
            dataset_name=cfg.eval_dataset,
            split=cfg.eval_split,
            tasks=[t for t in cfg.tasks if t in ("mixed_asr", "roman_asr")] or ["mixed_asr"],
            max_samples=cfg.max_eval_samples,
            max_audio_seconds=cfg.max_audio_seconds,
            streaming=cfg.streaming,
            seed=cfg.seed + 99,
        )
    )
    metrics = train_model(cfg, model, processor, train_samples, eval_samples, device=device)
    print("[Done] Final Metrics:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
