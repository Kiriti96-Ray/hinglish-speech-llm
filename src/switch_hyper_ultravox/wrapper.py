"""Model wrapper hooking SwitchHyper modules into UltravoxModel cleanly."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn

from .config import ArchMode, SwitchHyperConfig
from .losses import LossBreakdown, compute_combined_loss
from .modules import (
    ChunkAcousticRouter,
    EarlyLayerAccentHypernetwork,
    RoutingContext,
    SwitchHyperLoRALinear,
)


def _resolve_attr_parent(root: nn.Module, dotted_name: str) -> tuple[nn.Module, str]:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def _get_audio_encoder_layers(audio_tower: nn.Module) -> nn.ModuleList:
    if hasattr(audio_tower, "layers"):
        return audio_tower.layers
    if hasattr(audio_tower, "encoder") and hasattr(audio_tower.encoder, "layers"):
        return audio_tower.encoder.layers
    raise AttributeError("Could not locate encoder layers on audio_tower.")


class SwitchHyperUltravoxWrapper(nn.Module):
    """Wraps an Ultravox-compatible model with Sub-Utterance Routing and Dialect Hypernet."""

    def __init__(self, base_model: nn.Module, cfg: SwitchHyperConfig) -> None:
        super().__init__()
        self.base_model = base_model
        self.cfg = cfg
        self.mode = ArchMode(cfg.arch_mode)
        self.context = RoutingContext(record_routing=(self.mode != ArchMode.ZERO_SHOT))

        # Freeze pretrained speech encoder and LLM backbone; optionally train projector.
        for param in self.base_model.parameters():
            param.requires_grad_(False)
        if cfg.train_projector and self.mode != ArchMode.ZERO_SHOT:
            for param in self.base_model.multi_modal_projector.parameters():
                param.requires_grad_(True)

        self.lora_layers: list[SwitchHyperLoRALinear] = []
        self._wrap_language_model_layers()

        text_hidden = self._infer_text_hidden_size()
        audio_hidden = self._infer_audio_hidden_size()

        if self.mode in (ArchMode.UTTERANCE_ZIPPER, ArchMode.SWITCH_HYPER):
            self.chunk_router = ChunkAcousticRouter(
                hidden_size=text_hidden,
                num_subspaces=3,
                temperature=cfg.router_temperature,
            )
        else:
            self.chunk_router = None

        if self.mode == ArchMode.SWITCH_HYPER:
            self.accent_hypernet = EarlyLayerAccentHypernetwork(
                audio_hidden_size=audio_hidden,
                num_targets=max(1, len(self.lora_layers)),
                accent_rank=cfg.accent_rank,
                basis_dim=16,
                hyper_hidden_dim=cfg.hyper_hidden_dim,
            )
        else:
            self.accent_hypernet = None

        # Cached intermediates captured by forward hooks per pass.
        self._captured_early_audio: Optional[torch.Tensor] = None
        self._captured_projected_audio: Optional[torch.Tensor] = None
        self._active_audio_token_start_idx: Optional[torch.Tensor] = None
        self._active_audio_token_len: Optional[torch.Tensor] = None
        self._active_audio_lens: Optional[torch.Tensor] = None
        self._active_seq_len: Optional[int] = None
        self._last_audio_alpha: Optional[torch.Tensor] = None
        self._last_proj_audio_lens: Optional[torch.Tensor] = None
        self._hook_handles: list[Any] = []
        self._register_hooks()

    def _infer_text_hidden_size(self) -> int:
        cfg = self.base_model.config
        if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "hidden_size"):
            return int(cfg.text_config.hidden_size)
        if hasattr(cfg, "hidden_size"):
            return int(cfg.hidden_size)
        return int(self.base_model.language_model.config.hidden_size)

    def _infer_audio_hidden_size(self) -> int:
        cfg = self.base_model.config
        if hasattr(cfg, "audio_config") and hasattr(cfg.audio_config, "d_model"):
            return int(cfg.audio_config.d_model)
        if hasattr(cfg, "audio_config") and hasattr(cfg.audio_config, "hidden_size"):
            return int(cfg.audio_config.hidden_size)
        return int(self.base_model.audio_tower.config.d_model)

    def _wrap_language_model_layers(self) -> None:
        if self.mode == ArchMode.ZERO_SHOT:
            return
        targets = set(self.cfg.target_modules)
        lm = self.base_model.language_model
        to_wrap: list[tuple[str, nn.Linear]] = []
        for name, mod in lm.named_modules():
            leaf = name.split(".")[-1]
            if isinstance(mod, nn.Linear) and leaf in targets:
                to_wrap.append((name, mod))

        for target_id, (name, linear) in enumerate(to_wrap):
            parent, leaf = _resolve_attr_parent(lm, name)
            wrapped = SwitchHyperLoRALinear(
                base_layer=linear,
                target_id=target_id,
                context=self.context,
                mode=self.mode,
                rank=self.cfg.lora_rank,
                alpha=self.cfg.lora_alpha,
                dropout=self.cfg.lora_dropout,
                accent_rank=self.cfg.accent_rank,
                basis_dim=16,
                router_temperature=self.cfg.router_temperature,
            )
            wrapped.to(device=linear.weight.device, dtype=linear.weight.dtype)
            setattr(parent, leaf, wrapped)
            self.lora_layers.append(wrapped)

    def _register_hooks(self) -> None:
        if self.mode == ArchMode.ZERO_SHOT:
            return

        enc_layers = _get_audio_encoder_layers(self.base_model.audio_tower)
        early_idx = min(self.cfg.early_whisper_layer, len(enc_layers) - 1)

        def _early_hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            hidden = out[0] if isinstance(out, tuple) else out
            self._captured_early_audio = hidden

        def _proj_hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            hidden = out[0] if isinstance(out, tuple) else out
            self._captured_projected_audio = hidden

        def _lm_pre_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            inputs_embeds = kwargs.get("inputs_embeds")
            if inputs_embeds is None and len(args) > 0:
                inputs_embeds = args[0]
            if inputs_embeds is None:
                return

            bsz, seq_len, _ = inputs_embeds.shape
            device = inputs_embeds.device
            if seq_len == 1:
                # Decode step inside generate(): clear sequence audio mask, keep cached accent.
                self.context.clear_audio_routing()
                return

            self._prepare_routing_context(bsz=bsz, seq_len=seq_len, device=device)

        self._hook_handles.append(enc_layers[early_idx].register_forward_hook(_early_hook))
        self._hook_handles.append(
            self.base_model.multi_modal_projector.register_forward_hook(_proj_hook)
        )
        self._hook_handles.append(
            self.base_model.language_model.register_forward_pre_hook(
                _lm_pre_hook, with_kwargs=True
            )
        )

    def _prepare_routing_context(
        self,
        bsz: int,
        seq_len: int,
        device: torch.device,
    ) -> None:
        if self._captured_projected_audio is None or self.chunk_router is None:
            return

        proj = self._captured_projected_audio
        router_dtype = next(self.chunk_router.parameters()).dtype
        audio_probs, _ = self.chunk_router(proj.to(dtype=router_dtype))
        self._last_audio_alpha = audio_probs

        # Compute utterance-level weighted average for Zipper-LoRA baseline.
        audio_lens = self._active_audio_token_len
        if audio_lens is not None:
            t_proj = audio_probs.shape[1]
            idx = torch.arange(t_proj, device=device).unsqueeze(0)
            valid = (idx < audio_lens.to(device).unsqueeze(1)).unsqueeze(-1).to(audio_probs.dtype)
            self.context.utterance_alpha = (audio_probs * valid).sum(dim=1) / torch.clamp(
                valid.sum(dim=1), min=1.0
            )
            self._last_proj_audio_lens = audio_lens.to(device)
        else:
            self.context.utterance_alpha = audio_probs.mean(dim=1)
            self._last_proj_audio_lens = None

        if self.mode == ArchMode.SWITCH_HYPER:
            padded = audio_probs.new_zeros((bsz, seq_len, 3))
            mask = torch.zeros((bsz, seq_len, 1), dtype=torch.bool, device=device)
            starts = self._active_audio_token_start_idx
            lens = self._active_audio_token_len
            if starts is not None and lens is not None:
                n_audio = min(bsz, audio_probs.shape[0], len(starts), len(lens))
                for i in range(n_audio):
                    s_idx = int(starts[i].item())
                    length = min(int(lens[i].item()), audio_probs.shape[1], max(0, seq_len - s_idx))
                    if length > 0:
                        padded[i, s_idx : s_idx + length] = audio_probs[i, :length]
                        mask[i, s_idx : s_idx + length] = True
            self.context.audio_alpha_padded = padded
            self.context.audio_mask = mask

        if self.accent_hypernet is not None and self._captured_early_audio is not None:
            early = self._captured_early_audio.to(
                dtype=next(self.accent_hypernet.parameters()).dtype
            )
            self.context.accent_codes = self.accent_hypernet(early, self._active_audio_lens)

    def trainable_parameters(self) -> list[nn.Parameter]:
        """Return only trainable parameters (adapters, routers, hypernetwork)."""
        return [p for p in self.parameters() if p.requires_grad]

    def parameter_summary(self) -> dict[str, int]:
        """Count total vs. trainable parameters."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}

    def collect_mean_token_routing(self) -> Optional[torch.Tensor]:
        """Average recorded routing distributions across adapted LLM layers."""
        alphas = [
            layer.last_token_alpha
            for layer in self.lora_layers
            if layer.last_token_alpha is not None and layer.num_subspaces == 3
        ]
        if not alphas:
            return None
        return torch.stack(alphas, dim=0).mean(dim=0)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        audio_values: Optional[torch.Tensor] = None,
        audio_token_start_idx: Optional[torch.Tensor] = None,
        audio_token_len: Optional[torch.Tensor] = None,
        audio_lens: Optional[torch.Tensor] = None,
        audio_batch_size: Optional[torch.Tensor] = None,
        token_lang_targets: Optional[torch.Tensor] = None,
        audio_hi_ratios: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> tuple[Any, Optional[LossBreakdown]]:
        """Run base Ultravox forward and compute combined SwitchHyper loss when labels exist."""
        self.context.clear_all()
        self._captured_early_audio = None
        self._captured_projected_audio = None
        self._last_audio_alpha = None
        self._active_audio_token_start_idx = audio_token_start_idx
        self._active_audio_token_len = audio_token_len
        self._active_audio_lens = audio_lens

        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            audio_values=audio_values,
            audio_token_start_idx=audio_token_start_idx,
            audio_token_len=audio_token_len,
            audio_lens=audio_lens,
            audio_batch_size=audio_batch_size,
            **kwargs,
        )

        breakdown: Optional[LossBreakdown] = None
        if labels is not None and hasattr(outputs, "loss") and outputs.loss is not None:
            mean_token_alpha = self.collect_mean_token_routing()
            if self.mode == ArchMode.SWITCH_HYPER:
                breakdown = compute_combined_loss(
                    lm_loss=outputs.loss,
                    cfg=self.cfg,
                    lora_layers=self.lora_layers,
                    mean_token_alpha=mean_token_alpha,
                    token_lang_targets=token_lang_targets,
                    audio_alpha=self._last_audio_alpha,
                    audio_hi_ratios=audio_hi_ratios,
                    audio_lens=self._last_proj_audio_lens,
                )
            else:
                zero = torch.tensor(0.0, device=outputs.loss.device)
                breakdown = LossBreakdown(
                    total=outputs.loss,
                    lm_loss=outputs.loss.detach(),
                    ortho_loss=zero,
                    route_loss=zero,
                    balance_loss=zero,
                )
        return outputs, breakdown

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        audio_values: Optional[torch.Tensor] = None,
        audio_token_start_idx: Optional[torch.Tensor] = None,
        audio_token_len: Optional[torch.Tensor] = None,
        audio_lens: Optional[torch.Tensor] = None,
        audio_batch_size: Optional[torch.Tensor] = None,
        **generate_kwargs: Any,
    ) -> torch.Tensor:
        """Run autoregressive generation with cached acoustic/dialect routing."""
        self.context.clear_all()
        self._captured_early_audio = None
        self._captured_projected_audio = None
        self._last_audio_alpha = None
        self._active_audio_token_start_idx = audio_token_start_idx
        self._active_audio_token_len = audio_token_len
        self._active_audio_lens = audio_lens

        return self.base_model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            audio_values=audio_values,
            audio_token_start_idx=audio_token_start_idx,
            audio_token_len=audio_token_len,
            audio_lens=audio_lens,
            audio_batch_size=audio_batch_size,
            **generate_kwargs,
        )

    def save_adapter(self, output_dir: str | Path) -> None:
        """Save only the trainable adapter/router/hypernetwork weights + config."""
        import json

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        trainable_names = {name for name, p in self.named_parameters() if p.requires_grad}
        state = {
            name: tensor.detach().cpu()
            for name, tensor in self.state_dict().items()
            if name in trainable_names
        }
        torch.save(state, out_path / "switch_hyper_adapter.pt")
        with open(out_path / "switch_hyper_config.json", "w", encoding="utf-8") as handle:
            json.dump(self.cfg.to_dict(), handle, indent=2)

    def load_adapter(self, checkpoint_dir: str | Path, map_location: str = "cpu") -> None:
        """Load saved trainable adapter weights back into the wrapped model."""
        ckpt_file = Path(checkpoint_dir) / "switch_hyper_adapter.pt"
        state = torch.load(ckpt_file, map_location=map_location, weights_only=True)
        missing, unexpected = self.load_state_dict(state, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected adapter keys in {ckpt_file}: {unexpected}")
        trainable_names = {name for name, p in self.named_parameters() if p.requires_grad}
        missing_trainable = [m for m in missing if m in trainable_names]
        if missing_trainable:
            raise RuntimeError(f"Missing trainable adapter keys: {missing_trainable}")
