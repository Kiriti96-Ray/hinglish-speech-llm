"""Shared runtime helpers for device selection, model loading, and decoding."""

from __future__ import annotations

import random
from typing import Any, Optional

import numpy as np
import torch

from .config import SwitchHyperConfig
from .data import HinglishCollator, HinglishSample
from .metrics import evaluate_predictions
from .wrapper import SwitchHyperUltravoxWrapper


def seed_everything(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(requested: str = "auto") -> torch.device:
    """Pick MPS on Apple Silicon, CUDA when available, or CPU fallback."""
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    """Resolve safe mixed-precision dtype for the target backend."""
    if device.type == "cpu":
        return torch.float32
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    return mapping.get(dtype_name.lower(), torch.bfloat16)


def load_ultravox_components(
    cfg: SwitchHyperConfig,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[SwitchHyperUltravoxWrapper, Any]:
    """Load either pretrained Ultravox or an ungated Whisper+Qwen Speech LLM."""
    if cfg.model_id == "whisper-qwen" or (cfg.audio_encoder_id and cfg.llm_id):
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            WhisperFeatureExtractor,
            WhisperModel,
        )
        from .whisper_qwen import (
            SwiGLUMultimodalProjector,
            WhisperAudioTower,
            WhisperQwenProcessor,
            WhisperQwenSpeechLLM,
        )

        audio_id = cfg.audio_encoder_id or "openai/whisper-small"
        llm_id = cfg.llm_id or "Qwen/Qwen2.5-1.5B-Instruct"

        feature_extractor = WhisperFeatureExtractor.from_pretrained(audio_id)
        tokenizer = AutoTokenizer.from_pretrained(llm_id)
        processor = WhisperQwenProcessor(
            feature_extractor=feature_extractor,
            tokenizer=tokenizer,
            stack_factor=cfg.stack_factor,
        )

        whisper_full = WhisperModel.from_pretrained(audio_id, torch_dtype=dtype)
        audio_tower = WhisperAudioTower(whisper_full.encoder)
        llm = AutoModelForCausalLM.from_pretrained(llm_id, torch_dtype=dtype)
        if len(tokenizer) > llm.get_input_embeddings().weight.shape[0]:
            llm.resize_token_embeddings(len(tokenizer))

        projector = SwiGLUMultimodalProjector(
            audio_hidden_size=audio_tower.config.d_model,
            llm_hidden_size=llm.config.hidden_size,
            stack_factor=cfg.stack_factor,
        ).to(dtype=dtype)

        base_model = WhisperQwenSpeechLLM(
            audio_tower=audio_tower,
            multi_modal_projector=projector,
            language_model=llm,
            stack_factor=cfg.stack_factor,
        )
        base_model.to(device)
        wrapped = SwitchHyperUltravoxWrapper(base_model, cfg)
        wrapped.to(device)
        return wrapped, processor

    from transformers import AutoModel, AutoProcessor

    processor = AutoProcessor.from_pretrained(cfg.model_id, trust_remote_code=True)
    base_model = AutoModel.from_pretrained(
        cfg.model_id,
        trust_remote_code=True,
        torch_dtype=dtype,
    )
    base_model.to(device)
    wrapped = SwitchHyperUltravoxWrapper(base_model, cfg)
    wrapped.to(device)
    return wrapped, processor


def move_batch_to_device(
    batch: dict[str, Any],
    device: torch.device,
    float_dtype: Optional[torch.dtype] = None,
) -> dict[str, Any]:
    """Move tensor entries in a collated batch onto target device and optional float dtype."""
    moved: dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            if float_dtype is not None and v.is_floating_point():
                moved[k] = v.to(device=device, dtype=float_dtype)
            else:
                moved[k] = v.to(device=device)
        else:
            moved[k] = v
    return moved


@torch.no_grad()
def transcribe(
    model: SwitchHyperUltravoxWrapper,
    processor: Any,
    audio: np.ndarray,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 96,
    float_dtype: Optional[torch.dtype] = None,
) -> str:
    """Decode one clip without needing a reference transcript."""
    model.eval()
    collator = HinglishCollator(processor)
    prompt_text, _ = collator._format_chat(prompt, target=None)
    inputs = processor(
        text=[prompt_text],
        audio=[audio],
        sampling_rate=16000,
        return_tensors="pt",
    )
    inputs = move_batch_to_device(dict(inputs), device, float_dtype=float_dtype)
    prompt_len = int(inputs["input_ids"].shape[1])

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "no_repeat_ngram_size": 3,
    }
    if processor.tokenizer.pad_token_id is not None:
        gen_kwargs["pad_token_id"] = processor.tokenizer.pad_token_id
    if processor.tokenizer.eos_token_id is not None:
        gen_kwargs["eos_token_id"] = processor.tokenizer.eos_token_id

    gen_ids = model.generate(**inputs, **gen_kwargs)
    new_tokens = gen_ids[0, prompt_len:]
    pred_text = processor.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    return pred_text


@torch.no_grad()
def evaluate_samples(
    model: SwitchHyperUltravoxWrapper,
    processor: Any,
    samples: list[HinglishSample],
    device: torch.device,
    max_new_tokens: int = 96,
    float_dtype: Optional[torch.dtype] = None,
) -> tuple[dict[str, float], list[dict[str, Any]], Optional[np.ndarray]]:
    """Run greedy decoding on Hinglish evaluation samples and compute metrics."""
    preds: list[str] = []
    refs: list[str] = []
    tasks: list[str] = []
    records: list[dict[str, Any]] = []
    example_alpha: Optional[np.ndarray] = None

    for idx, sample in enumerate(samples):
        pred_text = transcribe(model, processor, sample.audio, sample.prompt, device, max_new_tokens, float_dtype)
        if idx == 0 and model._last_audio_alpha is not None:
            example_alpha = model._last_audio_alpha[0].detach().float().cpu().numpy()

        preds.append(pred_text)
        refs.append(sample.target)
        tasks.append(sample.task)
        records.append(
            {
                "task": sample.task,
                "source": sample.source,
                "hindi_ratio": sample.hindi_ratio,
                "reference": sample.target,
                "prediction": pred_text,
            }
        )

    metrics = evaluate_predictions(preds=preds, refs=refs, tasks=tasks)
    return metrics, records, example_alpha
