"""Offline end-to-end verification suite for SwitchHyper-Ultravox."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from compare_ablations import aggregate_ablation_runs
from infer import load_wav_mono_16k
from switch_hyper_ultravox.config import ArchMode, SwitchHyperConfig
from switch_hyper_ultravox.data import (
    HinglishSample,
    _decode_audio_entry,
    compute_token_lang_targets,
    devanagari_to_roman,
    estimate_hindi_word_ratio,
    resample_audio_to_16k,
)
from switch_hyper_ultravox.metrics import evaluate_predictions
from switch_hyper_ultravox.runtime import evaluate_samples
from switch_hyper_ultravox.viz import plot_ablation_comparison, plot_router_trajectory
from switch_hyper_ultravox.whisper_qwen import (
    SwiGLUMultimodalProjector,
    WhisperQwenSpeechLLM,
)
from switch_hyper_ultravox.wrapper import SwitchHyperUltravoxWrapper
from train import train_model


class _TinyTokenizer:
    """Minimal word-level tokenizer supporting Devanagari, Latin, and <|audio|>."""

    def __init__(self) -> None:
        self.vocab = {
            "<pad>": 0,
            "<bos>": 1,
            "<eos>": 2,
            "<|audio|>": 3,
            "transcribe": 4,
            "server": 5,
            "restart": 6,
            "karo": 7,
            "सरवर": 8,
            "करो": 9,
            "meeting": 10,
            "कल": 11,
            "kal": 12,
        }
        self.inv_vocab = {v: k for k, v in self.vocab.items()}
        self.chat_template = None
        self.pad_token_id = 0
        self.eos_token_id = 2

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for word in text.strip().split():
            if word not in self.vocab:
                idx = len(self.vocab)
                self.vocab[word] = idx
                self.inv_vocab[idx] = word
            ids.append(self.vocab[word])
        return ids

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        words = []
        for idx in ids:
            if skip_special_tokens and idx in (0, 1, 2, 3):
                continue
            words.append(self.inv_vocab.get(int(idx), ""))
        return " ".join(w for w in words if w)


class _TinyUltravoxProcessor:
    """Mimics UltravoxProcessor __call__ API for offline integration testing."""

    def __init__(self, audio_token_count: int = 4) -> None:
        self.tokenizer = _TinyTokenizer()
        self.audio_token_count = audio_token_count

    def __call__(
        self,
        text: list[str],
        audio: Optional[list[np.ndarray]] = None,
        sampling_rate: int = 16000,
        padding: bool = True,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        del sampling_rate, padding, return_tensors
        seq_list: list[list[int]] = []
        starts: list[int] = []
        lens: list[int] = []
        for t in text:
            ids = [1]
            start_idx = 1
            for tok in self.tokenizer.encode(t):
                if tok == self.tokenizer.vocab["<|audio|>"]:
                    start_idx = len(ids)
                    ids.extend([3] * self.audio_token_count)
                else:
                    ids.append(tok)
            seq_list.append(ids)
            starts.append(start_idx)
            lens.append(self.audio_token_count)

        max_len = max(len(s) for s in seq_list)
        input_ids = torch.zeros((len(seq_list), max_len), dtype=torch.long)
        attention_mask = torch.zeros((len(seq_list), max_len), dtype=torch.long)
        for i, seq in enumerate(seq_list):
            input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            attention_mask[i, : len(seq)] = 1

        bsz = len(text)
        # 16 raw frames -> stack_factor 4 -> 4 projected audio tokens
        mel_frames = 16
        audio_values = torch.zeros((bsz, 8, mel_frames), dtype=torch.float32)
        if audio is not None:
            for i, arr in enumerate(audio):
                chunk = torch.from_numpy(arr[: mel_frames * 8]).float()
                if chunk.numel() < mel_frames * 8:
                    chunk = F.pad(chunk, (0, mel_frames * 8 - chunk.numel()))
                audio_values[i] = chunk.view(8, mel_frames)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "audio_values": audio_values,
            "audio_token_start_idx": torch.tensor(starts, dtype=torch.long),
            "audio_token_len": torch.tensor(lens, dtype=torch.long),
            "audio_lens": torch.full((bsz,), mel_frames, dtype=torch.long),
            "audio_batch_size": torch.tensor([bsz], dtype=torch.long),
        }


class _TinyAudioTower(nn.Module):
    def __init__(self, in_ch: int = 8, d_audio: int = 16, num_layers: int = 4) -> None:
        super().__init__()
        self.config = SimpleNamespace(d_model=d_audio, hidden_size=d_audio)
        self.proj = nn.Linear(in_ch, d_audio)
        self.layers = nn.ModuleList(
            [nn.TransformerEncoderLayer(d_audio, nhead=2, dim_feedforward=32, batch_first=True) for _ in range(num_layers)]
        )

    def forward(self, audio_values: torch.Tensor) -> torch.Tensor:
        x = self.proj(audio_values.transpose(1, 2))  # (B, T, d_audio)
        for layer in self.layers:
            x = layer(x)
        return x


class _TinyProjector(nn.Module):
    def __init__(self, d_audio: int = 16, stack_factor: int = 4, d_llm: int = 32) -> None:
        super().__init__()
        self.stack_factor = stack_factor
        self.linear = nn.Linear(d_audio * stack_factor, d_llm)

    def forward(self, audio_hidden: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = audio_hidden.shape
        stacked = audio_hidden.reshape(bsz, seq_len // self.stack_factor, dim * self.stack_factor)
        return F.silu(self.linear(stacked))


class _TinyAttnBlock(nn.Module):
    def __init__(self, d_llm: int = 32) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d_llm, d_llm)
        self.k_proj = nn.Linear(d_llm, d_llm)
        self.v_proj = nn.Linear(d_llm, d_llm)
        self.o_proj = nn.Linear(d_llm, d_llm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (x.shape[-1] ** 0.5)
        seq_len = x.shape[1]
        causal = torch.triu(torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        return x + self.o_proj(torch.matmul(attn, v))


class _TinyLanguageModel(nn.Module):
    def __init__(self, vocab_size: int = 128, d_llm: int = 32, num_layers: int = 2) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=d_llm)
        self.embed = nn.Embedding(vocab_size, d_llm)
        self.layers = nn.ModuleList([_TinyAttnBlock(d_llm) for _ in range(num_layers)])
        self.lm_head = nn.Linear(d_llm, vocab_size, bias=False)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> SimpleNamespace:
        del attention_mask
        h = inputs_embeds
        for layer in self.layers:
            h = layer(h)
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return SimpleNamespace(logits=logits, loss=loss)


class _TinyUltravoxModel(nn.Module):
    """Test double matching UltravoxModel structure and forward/generate contracts."""

    def __init__(self, vocab_size: int = 128, d_audio: int = 16, d_llm: int = 32) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=d_llm,
            text_config=SimpleNamespace(hidden_size=d_llm),
            audio_config=SimpleNamespace(d_model=d_audio, hidden_size=d_audio),
        )
        self.audio_tower = _TinyAudioTower(in_ch=8, d_audio=d_audio, num_layers=4)
        self.multi_modal_projector = _TinyProjector(d_audio=d_audio, stack_factor=4, d_llm=d_llm)
        self.language_model = _TinyLanguageModel(vocab_size=vocab_size, d_llm=d_llm, num_layers=2)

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
    ) -> SimpleNamespace:
        del audio_lens, audio_batch_size, kwargs
        embeds = self.language_model.embed(input_ids).clone()
        if audio_values is not None and audio_token_start_idx is not None and audio_token_len is not None:
            enc = self.audio_tower(audio_values)
            proj = self.multi_modal_projector(enc)
            for b in range(input_ids.shape[0]):
                s = int(audio_token_start_idx[b].item())
                l = int(audio_token_len[b].item())
                embeds[b, s : s + l] = proj[b, :l]
        return self.language_model(inputs_embeds=embeds, attention_mask=attention_mask, labels=labels)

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
        max_new_tokens: int = 6,
        do_sample: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        del do_sample, kwargs
        out = self.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            audio_values=audio_values,
            audio_token_start_idx=audio_token_start_idx,
            audio_token_len=audio_token_len,
            audio_lens=audio_lens,
            audio_batch_size=audio_batch_size,
        )
        next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        generated = torch.cat([input_ids, next_tok], dim=1)
        for _ in range(max_new_tokens - 1):
            step_embeds = self.language_model.embed(generated[:, -1:])
            step_out = self.language_model(inputs_embeds=step_embeds)
            nxt = torch.argmax(step_out.logits[:, -1, :], dim=-1, keepdim=True)
            generated = torch.cat([generated, nxt], dim=1)
        return generated


class TestSwitchHyperEndToEnd(unittest.TestCase):
    def test_hinglish_text_and_metrics(self) -> None:
        roman = devanagari_to_roman("सरवर restart करो")
        self.assertIn("restart", roman)
        self.assertIn("karo", roman)

        ratio = estimate_hindi_word_ratio("कल morning meeting cancel करो")
        self.assertAlmostEqual(ratio, 0.4, places=2)

        metrics = evaluate_predictions(
            preds=["कल morning meeting cancel करो", "server restart karo"],
            refs=["कल morning meeting cancel करो", "server restart karo"],
            tasks=["mixed_asr", "roman_asr"],
        )
        self.assertEqual(metrics["wer"], 0.0)
        self.assertEqual(metrics["switch_boundary_acc"], 1.0)
        self.assertEqual(metrics["english_term_recall"], 1.0)
        self.assertEqual(metrics["script_consistency"], 1.0)

        resampled = resample_audio_to_16k(np.sin(np.linspace(0, 10, 4800)), orig_sr=48000)
        self.assertEqual(len(resampled), 1600)

        buf = io.BytesIO()
        wavfile.write(buf, 16000, np.zeros(800, dtype=np.int16))
        decoded = _decode_audio_entry({"bytes": buf.getvalue(), "path": None})
        self.assertIsNotNone(decoded)
        arr, sr = decoded
        self.assertEqual(sr, 16000)
        self.assertEqual(len(arr), 800)

    def test_configs_parse_cleanly(self) -> None:
        mini = SwitchHyperConfig.from_yaml(ROOT / "configs" / "mini_mps.yaml")
        mini_ungated = SwitchHyperConfig.from_yaml(ROOT / "configs" / "mini_mps_ungated.yaml")
        full = SwitchHyperConfig.from_yaml(ROOT / "configs" / "full_overnight.yaml")
        stage2 = SwitchHyperConfig.from_yaml(ROOT / "configs" / "stage2_asr_aligned.yaml")
        ablation = SwitchHyperConfig.from_yaml(ROOT / "configs" / "ablation_base.yaml")
        self.assertEqual(mini.arch_mode, "switch_hyper")
        self.assertEqual(mini_ungated.model_id, "whisper-qwen")
        self.assertTrue(mini_ungated.train_projector)
        self.assertTrue(mini_ungated.tensorboard)
        self.assertEqual(full.num_epochs, 2)
        self.assertEqual(stage2.grad_accum_steps, 4)
        self.assertGreater(stage2.projector_lr_mult, 1.0)
        self.assertEqual(ablation.max_train_samples, 1500)

    def test_all_arch_modes_forward_and_gradients(self) -> None:
        processor = _TinyUltravoxProcessor()
        batch = processor(
            text=["<|audio|> transcribe कल server restart करो"],
            audio=[np.ones(1600, dtype=np.float32) * 0.1],
        )
        batch["labels"] = batch["input_ids"].clone()
        batch["labels"][:, :6] = -100
        batch["token_lang_targets"] = compute_token_lang_targets(
            batch["input_ids"], batch["labels"], processor.tokenizer
        )
        batch["audio_hi_ratios"] = torch.tensor([0.5])

        for mode in (
            ArchMode.ZERO_SHOT,
            ArchMode.STATIC_LORA,
            ArchMode.UTTERANCE_ZIPPER,
            ArchMode.SWITCH_HYPER,
        ):
            base = _TinyUltravoxModel()
            cfg = SwitchHyperConfig(
                arch_mode=mode.value,
                lora_rank=4,
                lora_alpha=8.0,
                accent_rank=2,
                early_whisper_layer=1,
                hyper_hidden_dim=16,
            )
            wrapped = SwitchHyperUltravoxWrapper(base, cfg)
            summary = wrapped.parameter_summary()

            if mode == ArchMode.ZERO_SHOT:
                self.assertEqual(summary["trainable"], 0)
                continue

            self.assertGreater(summary["trainable"], 0)
            # Base model parameters must remain frozen.
            for name, p in wrapped.base_model.named_parameters():
                if "lora_" not in name and "token_router" not in name and "accent_basis" not in name:
                    self.assertFalse(p.requires_grad, f"{name} should be frozen")

            # Run 2 optimization steps so zero-init head_v updates head_u on step 2.
            opt = torch.optim.AdamW(wrapped.trainable_parameters(), lr=1e-2)
            for _ in range(2):
                opt.zero_grad()
                _, breakdown = wrapped(**batch)
                self.assertIsNotNone(breakdown)
                breakdown.total.backward()
                opt.step()

            if mode == ArchMode.SWITCH_HYPER:
                self.assertIsNotNone(wrapped.accent_hypernet.head_u.weight.grad)
                self.assertGreater(
                    wrapped.accent_hypernet.head_v.weight.grad.abs().sum().item(), 0.0
                )
                self.assertIsNotNone(wrapped._last_audio_alpha)

    def test_end_to_end_training_eval_save_load_and_plots(self) -> None:
        torch.manual_seed(0)
        processor = _TinyUltravoxProcessor()
        samples = [
            HinglishSample(
                audio=np.sin(np.linspace(0, 6.28, 1600)).astype(np.float32),
                sampling_rate=16000,
                transcript="कल meeting करो",
                task="mixed_asr",
                prompt="<|audio|> transcribe",
                target="कल meeting करो",
                hindi_ratio=0.66,
                source="synthetic",
            ),
            HinglishSample(
                audio=np.cos(np.linspace(0, 6.28, 1600)).astype(np.float32),
                sampling_rate=16000,
                transcript="server restart karo",
                task="roman_asr",
                prompt="<|audio|> transcribe",
                target="server restart karo",
                hindi_ratio=0.33,
                source="synthetic",
            ),
        ] * 4

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "run"
            tb_dir = Path(tmpdir) / "tb"
            cfg = SwitchHyperConfig(
                arch_mode=ArchMode.SWITCH_HYPER.value,
                train_projector=True,
                lora_rank=4,
                lora_alpha=8.0,
                accent_rank=2,
                early_whisper_layer=1,
                hyper_hidden_dim=16,
                batch_size=2,
                grad_accum_steps=1,
                num_epochs=4,
                learning_rate=5e-3,
                log_every=2,
                eval_every=100,
                output_dir=str(out_dir),
                tensorboard=True,
                tensorboard_dir=str(tb_dir),
            )
            base = _TinyUltravoxModel()
            model = SwitchHyperUltravoxWrapper(base, cfg)
            metrics = train_model(
                cfg=cfg,
                model=model,
                processor=processor,
                train_samples=samples,
                eval_samples=samples[:2],
                device=torch.device("cpu"),
            )
            self.assertIn("wer", metrics)
            self.assertTrue((out_dir / "best" / "switch_hyper_adapter.pt").exists())
            self.assertTrue((out_dir / "router_final.png").exists())
            self.assertTrue(any(tb_dir.glob("events.out.tfevents.*")))

            with open(out_dir / "history.json", "r", encoding="utf-8") as handle:
                hist = json.load(handle)
            self.assertGreater(len(hist), 1)
            self.assertLess(hist[-1]["lm_loss"], hist[0]["lm_loss"])

            # Verify clean reload + resume_from continuation in train_model
            resumed_dir = Path(tmpdir) / "resumed"
            resumed_cfg = SwitchHyperConfig(
                arch_mode=ArchMode.SWITCH_HYPER.value,
                train_projector=True,
                projector_lr_mult=2.5,
                resume_from=str(out_dir / "best"),
                lora_rank=4,
                lora_alpha=8.0,
                accent_rank=2,
                early_whisper_layer=1,
                hyper_hidden_dim=16,
                batch_size=2,
                grad_accum_steps=1,
                num_epochs=1,
                learning_rate=2e-3,
                log_every=2,
                eval_every=100,
                output_dir=str(resumed_dir),
                tensorboard=False,
            )
            reloaded = SwitchHyperUltravoxWrapper(_TinyUltravoxModel(), resumed_cfg)
            resumed_metrics = train_model(
                cfg=resumed_cfg,
                model=reloaded,
                processor=processor,
                train_samples=samples[:4],
                eval_samples=samples[:2],
                device=torch.device("cpu"),
            )
            self.assertIn("wer", resumed_metrics)
            eval_metrics, _, alpha_viz = evaluate_samples(
                reloaded, processor, samples[:2], device=torch.device("cpu"), max_new_tokens=4
            )
            self.assertIn("switch_boundary_acc", eval_metrics)
            self.assertIsNotNone(alpha_viz)

            plot_path = plot_router_trajectory(alpha_viz, Path(tmpdir) / "router.png")
            comp_path = plot_ablation_comparison(
                {"static_lora": {"wer": 0.42, "switch_boundary_acc": 0.55, "english_term_recall": 0.6},
                 "switch_hyper": eval_metrics},
                Path(tmpdir) / "ablation.png",
            )
            self.assertTrue(plot_path.exists())
            self.assertTrue(comp_path.exists())

            wav_path = Path(tmpdir) / "sample.wav"
            wavfile.write(wav_path, 48000, np.zeros(2400, dtype=np.int16))
            loaded = load_wav_mono_16k(wav_path)
            self.assertEqual(len(loaded), 800)

            summary = aggregate_ablation_runs(
                {"Static LoRA (r=24)": out_dir, "SwitchHyper (Ours)": out_dir},
                Path(tmpdir) / "ablation_summary.json",
                Path(tmpdir) / "ablation_bars.png",
            )
            self.assertIn("SwitchHyper (Ours)", summary)
            self.assertTrue((Path(tmpdir) / "ablation_bars.png").exists())

    def test_whisper_qwen_speech_llm_structure(self) -> None:
        base_uv = _TinyUltravoxModel(vocab_size=64, d_audio=16, d_llm=32)
        projector = SwiGLUMultimodalProjector(audio_hidden_size=16, llm_hidden_size=32, stack_factor=4)

        class _FakeEncoder(nn.Module):
            def __init__(self, tower: nn.Module) -> None:
                super().__init__()
                self.tower = tower
                self.config = tower.config
                self.layers = tower.layers

            def forward(self, audio_values: torch.Tensor) -> torch.Tensor:
                return self.tower(audio_values)

        class _FakeLLM(nn.Module):
            def __init__(self, lm: nn.Module) -> None:
                super().__init__()
                self.lm = lm
                self.config = lm.config

            def get_input_embeddings(self) -> nn.Module:
                return self.lm.embed

            def forward(self, inputs_embeds: torch.Tensor, attention_mask=None, labels=None):
                return self.lm(inputs_embeds=inputs_embeds, attention_mask=attention_mask, labels=labels)

            def generate(self, inputs_embeds: torch.Tensor, attention_mask=None, max_new_tokens: int = 3, **kwargs):
                del attention_mask, kwargs
                bsz = inputs_embeds.shape[0]
                return torch.full((bsz, max_new_tokens), 5, dtype=torch.long)

        model = WhisperQwenSpeechLLM(
            audio_tower=_FakeEncoder(base_uv.audio_tower),
            multi_modal_projector=projector,
            language_model=_FakeLLM(base_uv.language_model),
            stack_factor=4,
        )
        cfg = SwitchHyperConfig(
            model_id="whisper-qwen",
            train_projector=True,
            arch_mode=ArchMode.SWITCH_HYPER.value,
            lora_rank=4,
            early_whisper_layer=1,
            hyper_hidden_dim=16,
        )
        wrapped = SwitchHyperUltravoxWrapper(model, cfg)
        self.assertTrue(any(p.requires_grad for p in wrapped.base_model.multi_modal_projector.parameters()))

        input_ids = torch.tensor([[1, 3, 3, 3, 3, 4, 5]], dtype=torch.long)
        labels = torch.tensor([[-100, -100, -100, -100, -100, 4, 5]], dtype=torch.long)
        out, breakdown = wrapped(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            labels=labels,
            audio_values=torch.zeros((1, 8, 16)),
            audio_token_start_idx=torch.tensor([1]),
            audio_token_len=torch.tensor([4]),
            audio_lens=torch.tensor([16]),
        )
        self.assertIsNotNone(out.loss)
        self.assertIsNotNone(breakdown)
        breakdown.total.backward()

        gen = wrapped.generate(
            input_ids=torch.tensor([[1, 3, 3, 3, 3, 4]], dtype=torch.long),
            attention_mask=torch.ones((1, 6), dtype=torch.long),
            audio_values=torch.zeros((1, 8, 16)),
            audio_token_start_idx=torch.tensor([1]),
            audio_token_len=torch.tensor([4]),
            audio_lens=torch.tensor([16]),
            max_new_tokens=3,
        )
        self.assertEqual(gen.shape, (1, 9))


if __name__ == "__main__":
    unittest.main()
