"""Core architectural modules for SwitchHyper-Ultravox.

Implements:
- RoutingContext: shared per-forward state passed from audio hooks to LLM layers.
- ChunkAcousticRouter: sub-utterance router over projected audio chunks.
- EarlyLayerAccentHypernetwork: single-pass factorized hypernetwork conditioned on
  early-to-mid Whisper encoder states.
- SwitchHyperLoRALinear: unified linear wrapper supporting static LoRA, utterance-level
  Zipper-LoRA, and sub-utterance SwitchHyper-LoRA.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ArchMode


@dataclass
class RoutingContext:
    """Mutable per-batch routing state shared across wrapped LLM linear layers."""

    audio_alpha_padded: Optional[torch.Tensor] = None  # (B, S, K)
    audio_mask: Optional[torch.Tensor] = None  # (B, S, 1) bool
    utterance_alpha: Optional[torch.Tensor] = None  # (B, K)
    accent_codes: Optional[torch.Tensor] = None  # (B, num_targets, 2, accent_rank, basis_dim)
    record_routing: bool = False

    def clear_audio_routing(self) -> None:
        """Clear sequence-length audio routing maps while keeping cached accent codes."""
        self.audio_alpha_padded = None
        self.audio_mask = None

    def clear_all(self) -> None:
        """Reset all per-utterance context."""
        self.audio_alpha_padded = None
        self.audio_mask = None
        self.utterance_alpha = None
        self.accent_codes = None


class ChunkAcousticRouter(nn.Module):
    """Predicts per-chunk mixture weights over [Shared, Hindi, Indic-English] subspaces."""

    def __init__(
        self,
        hidden_size: int,
        num_subspaces: int = 3,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_subspaces = num_subspaces
        self.temperature = temperature
        mid = max(64, hidden_size // 8)
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, mid),
            nn.GELU(),
            nn.Linear(mid, num_subspaces),
        )
        # Initialize final layer small so initial routing starts balanced.
        nn.init.zeros_(self.net[-1].bias)
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=0.01)

    def forward(self, projected_audio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute chunk-level logits and probabilities from projected audio tokens.

        Args:
            projected_audio: Tensor of shape ``(B_audio, T_proj, D_llm)``.

        Returns:
            Tuple ``(probs, logits)`` each of shape ``(B_audio, T_proj, num_subspaces)``.
        """
        logits = self.net(projected_audio)
        probs = F.softmax(logits / self.temperature, dim=-1)
        return probs, logits


class EarlyLayerAccentHypernetwork(nn.Module):
    """Generates factorized rank-r accent modulation codes from early Whisper states."""

    def __init__(
        self,
        audio_hidden_size: int,
        num_targets: int,
        accent_rank: int = 2,
        basis_dim: int = 16,
        hyper_hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.num_targets = num_targets
        self.accent_rank = accent_rank
        self.basis_dim = basis_dim

        self.attn_pool = nn.Linear(audio_hidden_size, 1)
        self.trunk = nn.Sequential(
            nn.LayerNorm(audio_hidden_size),
            nn.Linear(audio_hidden_size, hyper_hidden_dim),
            nn.SiLU(),
            nn.Linear(hyper_hidden_dim, hyper_hidden_dim),
            nn.SiLU(),
        )
        code_dim = num_targets * accent_rank * basis_dim
        self.head_u = nn.Linear(hyper_hidden_dim, code_dim)
        self.head_v = nn.Linear(hyper_hidden_dim, code_dim)

        # Zero-init V head so initial accent delta is exactly 0 at training start.
        nn.init.zeros_(self.head_v.weight)
        nn.init.zeros_(self.head_v.bias)

    def forward(
        self,
        early_audio_states: torch.Tensor,
        audio_lens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Pool early encoder frames and emit per-target factorized LoRA codes.

        Args:
            early_audio_states: Tensor of shape ``(B_audio, T_enc, C_audio)``.
            audio_lens: Optional valid frame counts or sample counts; masked if <= T_enc.

        Returns:
            Tensor of shape ``(B_audio, num_targets, 2, accent_rank, basis_dim)``.
        """
        bsz, seq_len, _ = early_audio_states.shape
        scores = self.attn_pool(early_audio_states).squeeze(-1)  # (B, T)
        if audio_lens is not None:
            # Handle either encoder frame lengths or raw mel lengths gracefully.
            valid_lens = audio_lens.to(device=early_audio_states.device)
            if torch.max(valid_lens) > seq_len:
                # Whisper conv stem downsamples mel frames by 2x.
                valid_lens = torch.clamp((valid_lens + 1) // 2, min=1, max=seq_len)
            frame_idx = torch.arange(seq_len, device=early_audio_states.device).unsqueeze(0)
            valid_mask = frame_idx < valid_lens.unsqueeze(1)
            scores = scores.masked_fill(~valid_mask, float("-inf"))

        weights = F.softmax(scores, dim=-1).unsqueeze(-1)  # (B, T, 1)
        pooled = torch.sum(early_audio_states * weights, dim=1)  # (B, C_audio)
        h = self.trunk(pooled)

        u_codes = self.head_u(h).view(bsz, self.num_targets, self.accent_rank, self.basis_dim)
        v_codes = self.head_v(h).view(bsz, self.num_targets, self.accent_rank, self.basis_dim)
        return torch.stack([u_codes, v_codes], dim=2)


class SwitchHyperLoRALinear(nn.Module):
    """Unified LoRA wrapper supporting static, utterance Zipper, and SwitchHyper modes."""

    def __init__(
        self,
        base_layer: nn.Linear,
        target_id: int,
        context: RoutingContext,
        mode: ArchMode,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
        accent_rank: int = 2,
        basis_dim: int = 16,
        router_temperature: float = 1.0,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        for param in self.base_layer.parameters():
            param.requires_grad_(False)

        self.target_id = target_id
        self.context = context
        self.mode = mode
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.rank = rank
        self.scaling = alpha / max(1, rank)
        self.accent_rank = accent_rank
        self.accent_scaling = 1.0 / max(1, accent_rank)
        self.router_temperature = router_temperature
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.num_subspaces = 1 if mode == ArchMode.STATIC_LORA else 3
        if mode != ArchMode.ZERO_SHOT:
            self.lora_A = nn.Parameter(
                torch.empty(self.num_subspaces, rank, self.in_features)
            )
            self.lora_B = nn.Parameter(
                torch.zeros(self.num_subspaces, self.out_features, rank)
            )
            for k in range(self.num_subspaces):
                nn.init.kaiming_uniform_(self.lora_A[k], a=math.sqrt(5))
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)

        if mode == ArchMode.SWITCH_HYPER:
            self.token_router = nn.Linear(self.in_features, self.num_subspaces)
            nn.init.zeros_(self.token_router.bias)
            nn.init.normal_(self.token_router.weight, mean=0.0, std=0.01)

            self.accent_basis_in = nn.Parameter(torch.empty(basis_dim, self.in_features))
            self.accent_basis_out = nn.Parameter(torch.empty(self.out_features, basis_dim))
            nn.init.kaiming_uniform_(self.accent_basis_in, a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.accent_basis_out, a=math.sqrt(5))
        else:
            self.token_router = None
            self.register_parameter("accent_basis_in", None)
            self.register_parameter("accent_basis_out", None)

        self.last_token_alpha: Optional[torch.Tensor] = None

    def _resolve_subspace_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Determine per-token mixing weights ``(B, S, K)`` for the active mode."""
        bsz, seq_len, _ = x.shape
        if self.mode == ArchMode.STATIC_LORA:
            return x.new_ones((bsz, seq_len, 1))

        if self.mode == ArchMode.UTTERANCE_ZIPPER:
            if self.context.utterance_alpha is not None:
                utt_alpha = self.context.utterance_alpha.to(dtype=x.dtype, device=x.device)
                return utt_alpha.unsqueeze(1).expand(bsz, seq_len, self.num_subspaces)
            return x.new_full((bsz, seq_len, self.num_subspaces), 1.0 / self.num_subspaces)

        # SWITCH_HYPER: causal hidden-state routing for text tokens, spliced with
        # chunk-level acoustic routing weights over audio positions during prefill.
        token_alpha = F.softmax(self.token_router(x) / self.router_temperature, dim=-1)
        if (
            seq_len > 1
            and self.context.audio_alpha_padded is not None
            and self.context.audio_mask is not None
            and self.context.audio_alpha_padded.shape[1] == seq_len
        ):
            audio_alpha = self.context.audio_alpha_padded.to(dtype=x.dtype, device=x.device)
            mask = self.context.audio_mask.to(device=x.device)
            token_alpha = torch.where(mask, audio_alpha, token_alpha)
        return token_alpha

    def _compute_accent_delta(self, x_drop: torch.Tensor) -> Optional[torch.Tensor]:
        """Compute single-pass dialect/accent LoRA modulation if codes are active."""
        if (
            self.mode != ArchMode.SWITCH_HYPER
            or self.context.accent_codes is None
            or self.accent_basis_in is None
            or self.accent_basis_out is None
        ):
            return None

        codes = self.context.accent_codes[:, self.target_id]  # (B, 2, R_a, K_basis)
        codes = codes.to(dtype=x_drop.dtype, device=x_drop.device)
        c_u, c_v = codes[:, 0], codes[:, 1]
        u_acc = torch.einsum("brk,kd->brd", c_u, self.accent_basis_in)
        v_acc = torch.einsum("brk,dk->bdr", c_v, self.accent_basis_out)
        hidden = torch.einsum("bsd,brd->bsr", x_drop, u_acc)
        return torch.einsum("bsr,bdr->bsd", hidden, v_acc) * self.accent_scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply frozen base linear projection plus mode-specific LoRA/hyper deltas."""
        base_out = self.base_layer(x)
        if self.mode == ArchMode.ZERO_SHOT or self.lora_A is None or self.lora_B is None:
            return base_out

        squeezed = x.dim() == 2
        x_3d = x.unsqueeze(0) if squeezed else x
        x_drop = self.dropout(x_3d)

        alpha = self._resolve_subspace_weights(x_3d)  # (B, S, K)
        if self.context.record_routing:
            self.last_token_alpha = alpha

        lora_h = torch.einsum("bsd,krd->bskr", x_drop, self.lora_A)
        lora_all = torch.einsum("bskr,kdr->bskd", lora_h, self.lora_B)
        delta = torch.einsum("bsk,bskd->bsd", alpha, lora_all) * self.scaling

        accent_delta = self._compute_accent_delta(x_drop)
        if accent_delta is not None:
            delta = delta + accent_delta

        if squeezed:
            delta = delta.squeeze(0)
        return base_out + delta
