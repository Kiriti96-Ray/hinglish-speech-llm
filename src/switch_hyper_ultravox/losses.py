"""Loss functions for subspace decoupling, routing supervision, and load balancing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import torch
import torch.nn.functional as F

from .config import SwitchHyperConfig
from .modules import SwitchHyperLoRALinear


@dataclass
class LossBreakdown:
    """Scalar metrics returned for logging and checkpoint selection."""

    total: torch.Tensor
    lm_loss: torch.Tensor
    ortho_loss: torch.Tensor
    route_loss: torch.Tensor
    balance_loss: torch.Tensor


def compute_subspace_orthogonality_loss(
    lora_layers: Iterable[SwitchHyperLoRALinear],
) -> torch.Tensor:
    """Penalize overlap between Hindi (idx=1) and Indic-English (idx=2) LoRA subspaces."""
    losses: list[torch.Tensor] = []
    for layer in lora_layers:
        if layer.lora_A is None or layer.num_subspaces < 3:
            continue
        a_hi = F.normalize(layer.lora_A[1], dim=-1)
        a_en = F.normalize(layer.lora_A[2], dim=-1)
        gram = torch.matmul(a_hi, a_en.transpose(0, 1))
        losses.append(torch.mean(gram * gram))

    if not losses:
        return torch.tensor(0.0)
    return torch.stack(losses).mean()


def compute_routing_supervision_loss(
    token_alpha: Optional[torch.Tensor],
    token_lang_targets: Optional[torch.Tensor],
    audio_alpha: Optional[torch.Tensor],
    audio_hi_ratios: Optional[torch.Tensor],
    audio_lens: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Weakly supervise sub-utterance routing from script IDs and clip language ratios.

    Args:
        token_alpha: Mean routing probabilities across wrapped layers ``(B, S, 3)``.
        token_lang_targets: Target labels ``(B, S)`` with ``1=Hindi (Devanagari)``,
            ``2=English (Latin)``, ``-100=unsupervised``.
        audio_alpha: Chunk-level acoustic router probs ``(B_audio, T_proj, 3)``.
        audio_hi_ratios: Empirical Hindi word fraction in ``[0, 1]`` per clip ``(B_audio,)``.
        audio_lens: Optional valid projected lengths ``(B_audio,)``.
    """
    terms: list[torch.Tensor] = []

    if token_alpha is not None and token_lang_targets is not None:
        valid = token_lang_targets >= 0
        if torch.any(valid):
            # Target tokens supervise Hindi vs Indic-English relative preference while
            # letting the Shared branch absorb shared syntax freely.
            probs = token_alpha[valid]  # (N_valid, 3)
            targets = token_lang_targets[valid]
            hi_en_mass = torch.clamp(probs[:, 1] + probs[:, 2], min=1e-6)
            p_hi = probs[:, 1] / hi_en_mass
            y_hi = (targets == 1).to(dtype=probs.dtype)
            bce = -(
                y_hi * torch.log(torch.clamp(p_hi, min=1e-6))
                + (1.0 - y_hi) * torch.log(torch.clamp(1.0 - p_hi, min=1e-6))
            )
            terms.append(bce.mean())

    if audio_alpha is not None and audio_hi_ratios is not None:
        bsz, seq_len, _ = audio_alpha.shape
        if audio_lens is not None:
            idx = torch.arange(seq_len, device=audio_alpha.device).unsqueeze(0)
            mask = (idx < audio_lens.unsqueeze(1)).unsqueeze(-1).to(audio_alpha.dtype)
            denom = torch.clamp(mask.sum(dim=1), min=1.0)
            mean_alpha = (audio_alpha * mask).sum(dim=1) / denom
        else:
            mean_alpha = audio_alpha.mean(dim=1)

        hi_en = torch.clamp(mean_alpha[:, 1] + mean_alpha[:, 2], min=1e-6)
        pred_ratio = mean_alpha[:, 1] / hi_en
        target_ratio = audio_hi_ratios.to(device=pred_ratio.device, dtype=pred_ratio.dtype)
        terms.append(F.mse_loss(pred_ratio, target_ratio))

    if not terms:
        ref = token_alpha if token_alpha is not None else audio_alpha
        device = ref.device if ref is not None else "cpu"
        return torch.tensor(0.0, device=device)
    return torch.stack(terms).mean()


def compute_load_balance_loss(audio_alpha: Optional[torch.Tensor]) -> torch.Tensor:
    """Prevent router collapse onto a single subspace by keeping batch mean near uniform."""
    if audio_alpha is None:
        return torch.tensor(0.0)
    mean_probs = audio_alpha.mean(dim=(0, 1))
    uniform = torch.full_like(mean_probs, 1.0 / mean_probs.numel())
    return F.kl_div(
        torch.log(torch.clamp(mean_probs, min=1e-6)),
        uniform,
        reduction="sum",
    )


def compute_combined_loss(
    lm_loss: torch.Tensor,
    cfg: SwitchHyperConfig,
    lora_layers: list[SwitchHyperLoRALinear],
    mean_token_alpha: Optional[torch.Tensor] = None,
    token_lang_targets: Optional[torch.Tensor] = None,
    audio_alpha: Optional[torch.Tensor] = None,
    audio_hi_ratios: Optional[torch.Tensor] = None,
    audio_lens: Optional[torch.Tensor] = None,
) -> LossBreakdown:
    """Combine causal LM loss with architectural regularization losses."""
    device = lm_loss.device
    ortho = compute_subspace_orthogonality_loss(lora_layers).to(device)
    route = compute_routing_supervision_loss(
        token_alpha=mean_token_alpha,
        token_lang_targets=token_lang_targets,
        audio_alpha=audio_alpha,
        audio_hi_ratios=audio_hi_ratios,
        audio_lens=audio_lens,
    ).to(device)
    balance = compute_load_balance_loss(audio_alpha).to(device)

    total = (
        lm_loss
        + cfg.ortho_loss_weight * ortho
        + cfg.route_loss_weight * route
        + cfg.balance_loss_weight * balance
    )
    return LossBreakdown(
        total=total,
        lm_loss=lm_loss.detach(),
        ortho_loss=ortho.detach(),
        route_loss=route.detach(),
        balance_loss=balance.detach(),
    )
