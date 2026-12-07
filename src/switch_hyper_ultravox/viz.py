"""Matplotlib plotting utilities for router trajectories and ablation charts."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping, Sequence

# Ensure matplotlib writes config cleanly in read-only or sandboxed homes.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import contains_devanagari, devanagari_to_roman


def build_router_figure(
    audio_alpha: np.ndarray,
    title: str = "Sub-Utterance Acoustic Routing Weights",
    transcript: str = "",
) -> plt.Figure:
    """Create a matplotlib figure of [Shared, Hindi, Indic-English] routing weights."""
    probs = np.asarray(audio_alpha, dtype=np.float32)
    steps = np.arange(probs.shape[0])

    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(steps, probs[:, 0], label="Shared", linewidth=2.0, linestyle="--")
    ax.plot(steps, probs[:, 1], label="Hindi", linewidth=2.4)
    ax.plot(steps, probs[:, 2], label="Indic-English", linewidth=2.4)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Stacked Audio Chunk Index (t)")
    ax.set_ylabel("Routing Probability")
    display_text = devanagari_to_roman(transcript) if contains_devanagari(transcript) else transcript
    full_title = f"{title}\n{display_text}" if display_text else title
    ax.set_title(full_title, fontsize=10)
    ax.legend(loc="upper right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def plot_router_trajectory(
    audio_alpha: np.ndarray,
    output_path: str | Path,
    title: str = "Sub-Utterance Acoustic Routing Weights",
    transcript: str = "",
) -> Path:
    """Plot [Shared, Hindi, Indic-English] routing weights across audio chunks."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = build_router_figure(audio_alpha=audio_alpha, title=title, transcript=transcript)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_ablation_comparison(
    results_by_mode: Mapping[str, Mapping[str, float]],
    output_path: str | Path,
    metrics: Sequence[str] = ("wer", "switch_boundary_acc", "english_term_recall"),
) -> Path:
    """Render side-by-side ablation bar plots across evaluated models."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    modes = list(results_by_mode.keys())
    x = np.arange(len(modes))
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.8))
    if len(metrics) == 1:
        axes = [axes]

    for ax, metric in zip(axes, metrics):
        vals = [float(results_by_mode[m].get(metric, 0.0)) for m in modes]
        ax.bar(x, vals)
        ax.set_xticks(x)
        ax.set_xticklabels(modes, rotation=20, ha="right", fontsize=8)
        ax.set_title(metric)
        ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out
