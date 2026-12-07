"""Run Hinglish Speech LLM inference and router plotting on a custom WAV audio file."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from scipy.io import wavfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from switch_hyper_ultravox.config import SwitchHyperConfig
from switch_hyper_ultravox.data import (
    HinglishSample,
    build_task_prompt_and_target,
    resample_audio_to_16k,
)
from switch_hyper_ultravox.runtime import (
    evaluate_samples,
    load_ultravox_components,
    resolve_device,
    resolve_dtype,
)
from switch_hyper_ultravox.viz import plot_router_trajectory


def load_wav_mono_16k(wav_path: str | Path) -> np.ndarray:
    """Load a local audio file (WAV/FLAC/OGG via soundfile or scipy) at 16 kHz mono."""
    path = Path(wav_path)
    try:
        import soundfile as sf

        arr, sr = sf.read(path, dtype="float32")
    except Exception:
        sr, raw = wavfile.read(path)
        arr = np.asarray(raw, dtype=np.float32)
        if np.issubdtype(np.asarray(raw).dtype, np.integer):
            arr = arr / float(np.iinfo(np.asarray(raw).dtype).max)
    return resample_audio_to_16k(arr, orig_sr=int(sr), target_sr=16000)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Infer Hinglish speech using a saved checkpoint.")
    parser.add_argument(
        "--checkpoint",
        default="runs/aligned_hinglish_mps/best",
        help="Path to saved adapter directory.",
    )
    parser.add_argument("--audio", required=True, help="Path to local 16kHz/any-Hz WAV file.")
    parser.add_argument(
        "--task",
        choices=["mixed_asr", "roman_asr", "en_translate", "spoken_qa"],
        default="mixed_asr",
    )
    parser.add_argument("--question", default=None, help="Optional question for spoken_qa.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--plot-router", default=None, help="Optional PNG path for router plot.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_dir = Path(args.checkpoint)
    with open(ckpt_dir / "switch_hyper_config.json", "r", encoding="utf-8") as handle:
        cfg = SwitchHyperConfig(**json.load(handle))

    device = resolve_device(args.device)
    dtype = resolve_dtype(cfg.dtype, device)
    model, processor = load_ultravox_components(cfg, device=device, dtype=dtype)
    model.load_adapter(ckpt_dir, map_location=str(device))

    audio_arr = load_wav_mono_16k(args.audio)
    qa = (args.question, "") if args.question else None
    prompt, _ = build_task_prompt_and_target(transcript="", task=args.task, qa_pair=qa)
    sample = HinglishSample(
        audio=audio_arr,
        sampling_rate=16000,
        transcript="",
        task=args.task,
        prompt=prompt,
        target="",
        hindi_ratio=0.5,
        source=str(args.audio),
    )

    _, records, alpha_viz = evaluate_samples(
        model,
        processor,
        [sample],
        device=device,
        max_new_tokens=args.max_new_tokens,
        float_dtype=dtype,
    )
    prediction = records[0]["prediction"]
    print(f"[{args.task}] Prediction:\n{prediction}")
    if args.plot_router and alpha_viz is not None:
        out_png = plot_router_trajectory(
            alpha_viz,
            args.plot_router,
            title=f"Sub-Utterance Routing ({Path(args.audio).name})",
            transcript=prediction,
        )
        print(f"[Router Plot] Saved to {out_png}")


if __name__ == "__main__":
    main()
