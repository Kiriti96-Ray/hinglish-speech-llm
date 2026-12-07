"""Load the released adapter and the public Whisper baseline for short-clip comparisons."""

import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from .config import SwitchHyperConfig
from .data import build_task_prompt_and_target
from .runtime import load_ultravox_components, resolve_dtype, transcribe

ADAPTER = "Kiriti-Ray/switchhyper-hinglish"
ADAPTER_REVISION = "578f167b62f20c34bd63e7b69f48b3c8cd76001a"
WHISPER = "openai/whisper-large-v3-turbo"
WHISPER_REVISION = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"


def load_switchhyper(device, checkpoint=None):
    if checkpoint is None:
        checkpoint = snapshot_download(ADAPTER, revision=ADAPTER_REVISION, allow_patterns=["*.json", "*.pt"])
    cfg = SwitchHyperConfig(**json.loads((Path(checkpoint) / "switch_hyper_config.json").read_text()))
    dtype = resolve_dtype(cfg.dtype, device)
    model, processor = load_ultravox_components(cfg, torch.device("cpu"), dtype)
    model.load_adapter(checkpoint)
    model.to(device).eval()
    prompt, _ = build_task_prompt_and_target("", "mixed_asr")
    def predict(audio):
        return transcribe(model, processor, audio, prompt, device, float_dtype=dtype)
    return predict


def load_whisper(device):
    dtype = resolve_dtype("bfloat16", device)
    processor = WhisperProcessor.from_pretrained(WHISPER, revision=WHISPER_REVISION)
    model = WhisperForConditionalGeneration.from_pretrained(WHISPER, revision=WHISPER_REVISION, dtype=dtype)
    model.to(device).eval()

    @torch.inference_mode()
    def predict(audio):
        features = processor(audio, sampling_rate=16000, return_tensors="pt").input_features
        tokens = model.generate(features.to(device, dtype), task="transcribe", language="hi",
                                do_sample=False, max_new_tokens=96, num_beams=1)
        return processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()
    return predict
