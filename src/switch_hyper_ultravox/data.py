"""Hinglish streaming datasets, transliteration, multi-task formatting, and batch collation."""

from __future__ import annotations

import io
import math
import re
from dataclasses import dataclass
from typing import Any, Iterable, Optional

import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly

# Basic Devanagari-to-Roman transliteration tables for Hinglish Romanized targets.
_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "ny",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh",
    "ष": "sh", "स": "s", "ह": "h", "क़": "q", "ख़": "kh",
    "ग़": "gh", "ज़": "z", "ड़": "r", "ढ़": "rh", "फ़": "f",
    "य़": "y",
}
_VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo",
    "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ऑ": "o", "ऍ": "e",
}
_MATRAS = {
    "ा": "aa", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo",
    "ृ": "ri", "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ॉ": "o", "ॅ": "e",
}
_VIRAMA = "्"
_NASALS = {"ं": "n", "ँ": "n", "ः": "h", "़": ""}
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def contains_devanagari(text: str) -> bool:
    """Return True if text contains any Devanagari Unicode character."""
    return bool(_DEVANAGARI_RE.search(text))


def contains_latin(text: str) -> bool:
    """Return True if text contains any ASCII Latin letter."""
    return bool(_LATIN_RE.search(text))


def devanagari_to_roman(text: str) -> str:
    """Transliterate Devanagari spans inside Hinglish text into Romanized Hinglish."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        # Handle nukta combined base letters where possible
        if i + 1 < n and text[i + 1] == "़" and text[i : i + 2] in _CONSONANTS:
            ch = text[i : i + 2]
            step = 2
        else:
            step = 1

        if ch in _CONSONANTS:
            out.append(_CONSONANTS[ch])
            nxt = text[i + step] if i + step < n else ""
            if nxt == _VIRAMA:
                i += step + 1
                continue
            if nxt in _MATRAS:
                out.append(_MATRAS[nxt])
                i += step + 1
                continue
            # Suppress inherent schwa at word end
            if nxt and (nxt.isspace() or not _DEVANAGARI_RE.match(nxt)):
                pass
            elif nxt:
                out.append("a")
            i += step
            continue

        if ch in _VOWELS:
            out.append(_VOWELS[ch])
        elif ch in _MATRAS:
            out.append(_MATRAS[ch])
        elif ch in _NASALS:
            out.append(_NASALS[ch])
        elif ch == "।":
            out.append(".")
        else:
            out.append(ch)
        i += step
    return re.sub(r"\s+", " ", "".join(out)).strip()


def estimate_hindi_word_ratio(text: str, explicit_ratio: Optional[float] = None) -> float:
    """Estimate fraction of Hindi words in a Hinglish transcript."""
    if explicit_ratio is not None and 0.0 <= explicit_ratio <= 1.0:
        return float(explicit_ratio)
    words = [w for w in re.split(r"\s+", text.strip()) if w]
    if not words:
        return 0.5
    hi_count = sum(1 for w in words if contains_devanagari(w))
    en_count = sum(1 for w in words if contains_latin(w) and not contains_devanagari(w))
    total = hi_count + en_count
    if total == 0:
        return 0.5
    return hi_count / total


def resample_audio_to_16k(audio: np.ndarray, orig_sr: int, target_sr: int = 16000) -> np.ndarray:
    """Convert audio array to mono float32 at ``target_sr`` Hz."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1 if arr.shape[-1] <= 8 else 0)
    if orig_sr == target_sr:
        return arr
    gcd = math.gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // gcd
    down = int(orig_sr) // gcd
    return resample_poly(arr, up, down).astype(np.float32)


@dataclass
class HinglishSample:
    """Standardized training or evaluation sample."""

    audio: np.ndarray
    sampling_rate: int
    transcript: str
    task: str
    prompt: str
    target: str
    hindi_ratio: float
    source: str
    question: Optional[str] = None


def build_task_prompt_and_target(
    transcript: str,
    task: str,
    translation: Optional[str] = None,
    qa_pair: Optional[tuple[str, str]] = None,
) -> tuple[str, str]:
    """Create instruction prompt (with ``<|audio|>`` placeholder) and target response."""
    clean = transcript.strip()
    if task == "mixed_asr":
        prompt = (
            "<|audio|>\n"
            "Transcribe this Hinglish speech accurately in mixed Devanagari and Latin script."
        )
        return prompt, clean

    if task == "roman_asr":
        prompt = (
            "<|audio|>\n"
            "Transcribe this Hinglish speech strictly in Romanized Latin script."
        )
        return prompt, devanagari_to_roman(clean)

    if task == "en_translate":
        prompt = (
            "<|audio|>\n"
            "Listen to this Hinglish audio and state its meaning clearly in English."
        )
        # If no LLM translation is cached yet, provide Romanized fallback during raw streaming
        target = translation.strip() if translation else devanagari_to_roman(clean)
        return prompt, target

    if task == "spoken_qa":
        question, answer = qa_pair or (
            "What is the main topic or action discussed in this Hinglish clip?",
            devanagari_to_roman(clean),
        )
        prompt = f"<|audio|>\nListen to the Hinglish audio and answer: {question}"
        return prompt, answer.strip()

    raise ValueError(f"Unsupported Hinglish task: {task}")


def _extract_transcript_and_ratio(row: dict[str, Any]) -> tuple[str, Optional[float]]:
    raw = (
        row.get("transcript")
        or row.get("text")
        or row.get("sentence")
        or row.get("normalized_text")
        or ""
    )
    text = re.sub(r"^\s*<[^>]+>\s*", "", str(raw)).strip()
    ratio = None
    for key in ("hindi_ratio", "hi_ratio", "code_switch_ratio"):
        if key in row and row[key] is not None:
            try:
                ratio = float(row[key])
            except (TypeError, ValueError):
                ratio = None
            break
    if ratio is None and "hindi_word_count" in row and "english_word_count" in row:
        hi = float(row["hindi_word_count"] or 0.0)
        en = float(row["english_word_count"] or 0.0)
        if hi + en > 0:
            ratio = hi / (hi + en)
    return str(text).strip(), ratio


def _decode_audio_entry(audio_info: Any) -> Optional[tuple[np.ndarray, int]]:
    """Decode HF audio entry across datasets v2-v5 (AudioDecoder, dict array, or raw bytes)."""
    if audio_info is None:
        return None
    # datasets >= 4.0 torchcodec AudioDecoder
    if hasattr(audio_info, "get_all_samples"):
        samples = audio_info.get_all_samples()
        arr = samples.data.detach().cpu().numpy()
        if arr.ndim == 2:
            arr = arr.mean(axis=0)
        return arr.astype(np.float32), int(samples.sample_rate)

    if isinstance(audio_info, dict):
        if "array" in audio_info and audio_info["array"] is not None:
            return np.asarray(audio_info["array"], dtype=np.float32), int(
                audio_info.get("sampling_rate", 16000)
            )
        raw_bytes = audio_info.get("bytes")
        path = audio_info.get("path")
        if raw_bytes is not None:
            try:
                import soundfile as sf

                arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
                return np.asarray(arr, dtype=np.float32), int(sr)
            except Exception:
                sr, arr = wavfile.read(io.BytesIO(raw_bytes))
                arr_f = np.asarray(arr, dtype=np.float32)
                if np.issubdtype(np.asarray(arr).dtype, np.integer):
                    arr_f = arr_f / float(np.iinfo(np.asarray(arr).dtype).max)
                return arr_f, int(sr)
        if path:
            try:
                import soundfile as sf

                arr, sr = sf.read(path, dtype="float32")
                return np.asarray(arr, dtype="float32"), int(sr)
            except Exception:
                sr, arr = wavfile.read(path)
                arr_f = np.asarray(arr, dtype=np.float32)
                if np.issubdtype(np.asarray(arr).dtype, np.integer):
                    arr_f = arr_f / float(np.iinfo(np.asarray(arr).dtype).max)
                return arr_f, int(sr)
    return None


def iter_hf_hinglish_samples(
    dataset_name: str,
    split: str,
    tasks: list[str],
    max_samples: int,
    max_audio_seconds: float = 15.0,
    streaming: bool = True,
    seed: int = 42,
    shuffle_buffer: int = 0,
) -> Iterable[HinglishSample]:
    """Stream samples from Hugging Face datasets (MUCS-Hinglish, agarwalayushi/hinglish, Svarah)."""
    from datasets import Audio, load_dataset

    ds = load_dataset(dataset_name, split=split, streaming=streaming)
    if hasattr(ds, "cast_column") and "audio" in getattr(ds, "column_names", ["audio"]):
        # decode=False avoids torchcodec dependency in datasets>=4 while decoding WAV/FLAC safely.
        ds = ds.cast_column("audio", Audio(decode=False))
    if streaming and shuffle_buffer > 0 and hasattr(ds, "shuffle"):
        ds = ds.shuffle(seed=seed, buffer_size=shuffle_buffer)

    rng = np.random.default_rng(seed)
    yielded = 0
    for row in ds:
        if yielded >= max_samples:
            break
        decoded = _decode_audio_entry(row.get("audio"))
        if decoded is None:
            continue
        raw_arr, sr = decoded
        arr = resample_audio_to_16k(raw_arr, orig_sr=sr, target_sr=16000)
        duration = len(arr) / 16000.0
        if duration < 0.5 or duration > max_audio_seconds:
            continue

        transcript, raw_ratio = _extract_transcript_and_ratio(row)
        if not transcript:
            continue

        task = tasks[int(rng.integers(0, len(tasks)))]
        prompt, target = build_task_prompt_and_target(
            transcript=transcript,
            task=task,
            translation=row.get("english_translation"),
        )
        yield HinglishSample(
            audio=arr,
            sampling_rate=16000,
            transcript=transcript,
            task=task,
            prompt=prompt,
            target=target,
            hindi_ratio=estimate_hindi_word_ratio(transcript, raw_ratio),
            source=dataset_name,
        )
        yielded += 1


def compute_token_lang_targets(
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    tokenizer: Any,
) -> torch.Tensor:
    """Assign weak token-level script labels on supervised response tokens.

    Labels: ``1=Devanagari/Hindi``, ``2=Latin/Indic-English``, ``-100=ignore``.
    """
    lang_targets = torch.full_like(labels, -100)
    bsz, seq_len = labels.shape
    for b in range(bsz):
        for s in range(seq_len):
            tok_id = int(labels[b, s].item())
            if tok_id < 0:
                continue
            piece = tokenizer.decode([tok_id], skip_special_tokens=True)
            if not piece:
                continue
            has_hi = contains_devanagari(piece)
            has_en = contains_latin(piece)
            if has_hi and not has_en:
                lang_targets[b, s] = 1
            elif has_en and not has_hi:
                lang_targets[b, s] = 2
    return lang_targets


class HinglishCollator:
    """Formats prompt + audio + target response via UltravoxProcessor for MPS training."""

    def __init__(self, processor: Any) -> None:
        self.processor = processor

    def _format_chat(self, prompt: str, target: Optional[str] = None) -> tuple[str, str]:
        tok = self.processor.tokenizer
        user_turns = [{"role": "user", "content": prompt}]
        if hasattr(tok, "apply_chat_template") and tok.chat_template:
            prompt_str = tok.apply_chat_template(
                user_turns, tokenize=False, add_generation_prompt=True
            )
            if target is None:
                return prompt_str, prompt_str
            full_turns = user_turns + [{"role": "assistant", "content": target}]
            full_str = tok.apply_chat_template(
                full_turns, tokenize=False, add_generation_prompt=False
            )
            return prompt_str, full_str

        prompt_str = f"User: {prompt}\nAssistant: "
        full_str = prompt_str + (target or "")
        return prompt_str, full_str

    def __call__(self, batch: list[HinglishSample]) -> dict[str, Any]:
        prompt_texts: list[str] = []
        full_texts: list[str] = []
        audios: list[np.ndarray] = []
        hi_ratios: list[float] = []

        for sample in batch:
            p_str, f_str = self._format_chat(sample.prompt, sample.target)
            prompt_texts.append(p_str)
            full_texts.append(f_str)
            audios.append(sample.audio)
            hi_ratios.append(sample.hindi_ratio)

        # UltravoxProcessor forwards kwargs to audio_processor which already passes padding="longest".
        call_kwargs: dict[str, Any] = {"sampling_rate": 16000, "return_tensors": "pt"}
        try:
            model_inputs = self.processor(text=full_texts, audio=audios, **call_kwargs)
            prompt_only = self.processor(text=prompt_texts, audio=audios, **call_kwargs)
        except TypeError:
            model_inputs = self.processor(
                text=full_texts, audio=audios, padding=True, **call_kwargs
            )
            prompt_only = self.processor(
                text=prompt_texts, audio=audios, padding=True, **call_kwargs
            )

        input_ids = model_inputs["input_ids"]
        attention_mask = model_inputs["attention_mask"]
        labels = input_ids.clone()

        for i in range(len(batch)):
            prompt_len = int(prompt_only["attention_mask"][i].sum().item())
            non_pad = torch.nonzero(attention_mask[i] != 0, as_tuple=False)
            start = int(non_pad[0].item()) if len(non_pad) > 0 else 0
            labels[i, : start + prompt_len] = -100
        labels[attention_mask == 0] = -100

        model_inputs["labels"] = labels
        model_inputs["token_lang_targets"] = compute_token_lang_targets(
            input_ids=input_ids,
            labels=labels,
            tokenizer=self.processor.tokenizer,
        )
        model_inputs["audio_hi_ratios"] = torch.tensor(hi_ratios, dtype=torch.float32)
        return dict(model_inputs)
