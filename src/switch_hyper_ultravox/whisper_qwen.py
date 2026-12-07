"""Ungated Speech LLM builder combining Whisper encoder + StackAudioFrames + Qwen2.5."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class StackAudioFrames(nn.Module):
    """Packs consecutive audio encoder frames along the time axis by ``stack_factor``."""

    def __init__(self, stack_factor: int = 8) -> None:
        super().__init__()
        self.stack_factor = stack_factor

    def forward(self, audio_embeds: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, hidden = audio_embeds.shape
        rem = seq_len % self.stack_factor
        if rem != 0:
            pad_len = self.stack_factor - rem
            audio_embeds = F.pad(audio_embeds, (0, 0, 0, pad_len))
            seq_len += pad_len
        return audio_embeds.reshape(bsz, seq_len // self.stack_factor, hidden * self.stack_factor)


class SwiGLUMultimodalProjector(nn.Module):
    """Ultravox-style stacked frame projector mapping Whisper states to LLM hidden dim."""

    def __init__(
        self,
        audio_hidden_size: int,
        llm_hidden_size: int,
        stack_factor: int = 8,
    ) -> None:
        super().__init__()
        self.stacker = StackAudioFrames(stack_factor=stack_factor)
        dim_in = audio_hidden_size * stack_factor
        mid_dim = max(llm_hidden_size, min(4096, llm_hidden_size * 2))
        self.ln_in = nn.LayerNorm(dim_in)
        self.gate_proj = nn.Linear(dim_in, mid_dim, bias=False)
        self.up_proj = nn.Linear(dim_in, mid_dim, bias=False)
        self.down_proj = nn.Linear(mid_dim, llm_hidden_size, bias=False)
        self.ln_out = nn.LayerNorm(llm_hidden_size)

    def forward(self, audio_hidden: torch.Tensor) -> torch.Tensor:
        stacked = self.stacker(audio_hidden)
        x = self.ln_in(stacked)
        gated = F.silu(self.gate_proj(x)) * self.up_proj(x)
        return self.ln_out(self.down_proj(gated))


class WhisperAudioTower(nn.Module):
    """Exposes HuggingFace WhisperEncoder with `.layers` compatible with Ultravox hooks."""

    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder
        self.config = encoder.config
        self.layers = encoder.layers

    def forward(self, audio_values: torch.Tensor) -> torch.Tensor:
        outputs = self.encoder(input_features=audio_values)
        return outputs.last_hidden_state


class WhisperQwenProcessor:
    """Unified processor pairing WhisperFeatureExtractor and a Qwen2.5 tokenizer."""

    AUDIO_TOKEN = "<|audio|>"

    def __init__(
        self,
        feature_extractor: Any,
        tokenizer: Any,
        stack_factor: int = 8,
    ) -> None:
        self.feature_extractor = feature_extractor
        self.tokenizer = tokenizer
        self.stack_factor = stack_factor
        if self.AUDIO_TOKEN not in self.tokenizer.get_vocab():
            self.tokenizer.add_special_tokens({"additional_special_tokens": [self.AUDIO_TOKEN]})
        self.audio_token_id = self.tokenizer.convert_tokens_to_ids(self.AUDIO_TOKEN)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def __call__(
        self,
        text: list[str] | str,
        audio: Optional[list[np.ndarray] | np.ndarray] = None,
        sampling_rate: int = 16000,
        return_tensors: str = "pt",
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        del return_tensors, kwargs
        texts = [text] if isinstance(text, str) else list(text)
        if audio is None:
            audios: list[np.ndarray] = []
        elif isinstance(audio, np.ndarray) and audio.ndim == 1:
            audios = [audio]
        else:
            audios = [np.asarray(a, dtype=np.float32) for a in audio]

        hop_length = int(getattr(self.feature_extractor, "hop_length", 160))
        enc_lens: list[int] = []
        tok_lens: list[int] = []
        for wav in audios:
            mel_frames = max(2, math.ceil(len(wav) / hop_length))
            enc_len = max(1, (mel_frames + 1) // 2)
            enc_lens.append(enc_len)
            tok_lens.append(max(1, math.ceil(enc_len / self.stack_factor)))

        if audios:
            feat_out = self.feature_extractor(
                audios,
                sampling_rate=sampling_rate,
                return_tensors="pt",
            )
            audio_values = feat_out["input_features"]
        else:
            audio_values = None

        expanded_ids: list[list[int]] = []
        starts: list[int] = []
        for idx, t in enumerate(texts):
            raw_ids = self.tokenizer.encode(t, add_special_tokens=False)
            n_audio = tok_lens[idx] if idx < len(tok_lens) else 0
            seq: list[int] = []
            start_idx = 0
            replaced = False
            for tok_id in raw_ids:
                if tok_id == self.audio_token_id and n_audio > 0 and not replaced:
                    start_idx = len(seq)
                    seq.extend([self.audio_token_id] * n_audio)
                    replaced = True
                else:
                    seq.append(tok_id)
            expanded_ids.append(seq)
            starts.append(start_idx)

        max_len = max(len(s) for s in expanded_ids)
        pad_id = int(self.tokenizer.pad_token_id or 0)
        input_ids = torch.full((len(expanded_ids), max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(expanded_ids), max_len), dtype=torch.long)
        for i, seq in enumerate(expanded_ids):
            input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            attention_mask[i, : len(seq)] = 1

        out: dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if audio_values is not None:
            out["audio_values"] = audio_values
            out["audio_token_start_idx"] = torch.tensor(starts, dtype=torch.long)
            out["audio_token_len"] = torch.tensor(tok_lens, dtype=torch.long)
            out["audio_lens"] = torch.tensor(enc_lens, dtype=torch.long)
            out["audio_batch_size"] = torch.tensor([len(audios)], dtype=torch.long)
        return out


class WhisperQwenSpeechLLM(nn.Module):
    """Ungated Speech LLM sharing Ultravox's audio_tower / projector / language_model layout."""

    def __init__(
        self,
        audio_tower: WhisperAudioTower,
        multi_modal_projector: SwiGLUMultimodalProjector,
        language_model: nn.Module,
        stack_factor: int = 8,
    ) -> None:
        super().__init__()
        self.audio_tower = audio_tower
        self.multi_modal_projector = multi_modal_projector
        self.language_model = language_model
        self.stack_factor = stack_factor
        self.config = SimpleNamespace(
            hidden_size=language_model.config.hidden_size,
            text_config=language_model.config,
            audio_config=audio_tower.config,
            stack_factor=stack_factor,
        )

    def _build_inputs_embeds(
        self,
        input_ids: torch.Tensor,
        audio_values: Optional[torch.Tensor] = None,
        audio_token_start_idx: Optional[torch.Tensor] = None,
        audio_token_len: Optional[torch.Tensor] = None,
        audio_lens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        embed_fn = self.language_model.get_input_embeddings()
        embeds = embed_fn(input_ids).clone()
        if (
            audio_values is None
            or audio_token_start_idx is None
            or audio_token_len is None
        ):
            return embeds

        enc_states = self.audio_tower(audio_values)  # (B, 1500, d_audio)
        if audio_lens is not None:
            max_enc = int(torch.max(audio_lens).item())
        else:
            max_enc = int(torch.max(audio_token_len).item()) * self.stack_factor
        active_frames = min(
            enc_states.shape[1],
            math.ceil(max_enc / self.stack_factor) * self.stack_factor,
        )
        proj = self.multi_modal_projector(enc_states[:, :active_frames, :])

        for b in range(input_ids.shape[0]):
            s_idx = int(audio_token_start_idx[b].item())
            t_len = min(
                int(audio_token_len[b].item()),
                proj.shape[1],
                max(0, embeds.shape[1] - s_idx),
            )
            if t_len > 0:
                embeds[b, s_idx : s_idx + t_len] = proj[b, :t_len].to(dtype=embeds.dtype)
        return embeds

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
        **kwargs: Any,
    ) -> Any:
        del audio_batch_size
        inputs_embeds = self._build_inputs_embeds(
            input_ids=input_ids,
            audio_values=audio_values,
            audio_token_start_idx=audio_token_start_idx,
            audio_token_len=audio_token_len,
            audio_lens=audio_lens,
        )
        return self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
            **kwargs,
        )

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
        del audio_batch_size
        inputs_embeds = self._build_inputs_embeds(
            input_ids=input_ids,
            audio_values=audio_values,
            audio_token_start_idx=audio_token_start_idx,
            audio_token_len=audio_token_len,
            audio_lens=audio_lens,
        )
        generated = self.language_model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            **generate_kwargs,
        )
        # Prepend dummy prompt IDs when generate(inputs_embeds=...) returns only new tokens
        # so runtime slicing gen_ids[0, prompt_len:] stays uniform across backends.
        prompt_len = input_ids.shape[1]
        if generated.shape[1] < prompt_len or not torch.equal(generated[:, :prompt_len], input_ids):
            return torch.cat([input_ids, generated], dim=1)
        return generated
