"""Decode the fixed clip manifest, cache individual predictions, and score by domain."""

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

import requests
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from switch_hyper_ultravox.comparison import load_switchhyper, load_whisper
from switch_hyper_ultravox.metrics import evaluate_predictions
from switch_hyper_ultravox.runtime import resolve_device


def sarvam(path):
    with path.open("rb") as audio:
        response = requests.post("https://api.sarvam.ai/speech-to-text",
                                 headers={"api-subscription-key": os.environ["SARVAM_API_KEY"]},
                                 files={"file": (path.name, audio, "audio/wav")},
                                 data={"model": "saaras:v4", "language_code": "hi-IN", "mode": "codemix"},
                                 timeout=60)
    response.raise_for_status()
    return response.json()["transcript"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["switchhyper", "whisper", "sarvam"])
    parser.add_argument("--manifest", type=Path, default=ROOT / "runs/comparison/manifest.json")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--reviewed-references", type=Path, help="Completed blind review JSON from review.html")
    args = parser.parse_args()
    rows = json.loads(args.manifest.read_text())
    if args.reviewed_references:
        reviewed = json.loads(args.reviewed_references.read_text())
        expected = {row["sha256"] for row in rows}
        if set(reviewed) != expected or not all(isinstance(text, str) and text.strip() for text in reviewed.values()):
            parser.error("The reviewed file must contain one nonempty transcript per manifest recording")
        rows = [{**row, "reference": reviewed[row["sha256"]]} for row in rows]
    out = args.manifest.parent / args.model
    out.mkdir(exist_ok=True)
    device = resolve_device()
    if args.model == "switchhyper":
        predict = load_switchhyper(device, args.checkpoint)
    elif args.model == "whisper":
        predict = load_whisper(device)
    elif not os.environ.get("SARVAM_API_KEY"):
        parser.error("SARVAM_API_KEY is required for the commercial API")
    scored = []
    for i, row in enumerate(rows):
        path = args.manifest.parent / row["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Audio differs from manifest: {path.name}")
        result_path = out / (path.stem + ".json")
        if result_path.exists():
            result = json.loads(result_path.read_text())
            if result["sha256"] != row["sha256"]:
                raise ValueError(f"Stale cached result for {path.name}")
        else:
            rate, audio = wavfile.read(path)
            if rate != 16000:
                raise ValueError(f"Expected 16 kHz WAV: {path.name}")
            waveform = audio.astype("float32") / 32768
            start = time.perf_counter()
            transcript = sarvam(path) if args.model == "sarvam" else predict(waveform)
            result = dict(sha256=row["sha256"], prediction=transcript,
                          latency_seconds=time.perf_counter()-start)
            tmp = result_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, ensure_ascii=False))
            tmp.replace(result_path)
        scored.append({**row, **result})
        if (i+1) % 10 == 0:
            print(f"{args.model}: {i+1}/{len(rows)}", flush=True)
    metrics = {}
    for domain in ["all"] + sorted({r["domain"] for r in rows}):
        group = [r for r in scored if domain == "all" or r["domain"] == domain]
        m = evaluate_predictions([r["prediction"] for r in group], [r["reference"] for r in group],
                                 ["mixed_asr"] * len(group))
        m.pop("script_consistency")
        m["median_seconds"] = statistics.median(r["latency_seconds"] for r in group)
        m["real_time_factor"] = sum(r["latency_seconds"] for r in group) / sum(r["seconds"] for r in group)
        metrics[domain] = m
    payload = dict(model=args.model, device="remote-api" if args.model == "sarvam" else str(device),
                   metrics=metrics, samples=scored)
    filename = "results-reviewed.json" if args.reviewed_references else "results.json"
    (out / filename).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
