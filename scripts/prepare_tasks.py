"""Build an enriched multi-task Hinglish JSONL manifest (translation + QA metadata)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from switch_hyper_ultravox.data import devanagari_to_roman, estimate_hindi_word_ratio


def _heuristic_qa_from_transcript(transcript: str) -> tuple[str, str]:
    roman = devanagari_to_roman(transcript)
    words = [w for w in roman.split() if len(w) > 3]
    keyword = words[0] if words else "the topic"
    question = f"What does the speaker explain regarding '{keyword}' in this clip?"
    return question, roman


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare cached Hinglish multi-task metadata.")
    parser.add_argument("--dataset", default="dianavdavidson/MUCS-Hinglish")
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--out", default="data_cache/hinglish_tasks.jsonl")
    return parser.parse_args()


def main() -> None:
    from datasets import load_dataset

    args = parse_args()
    ds = load_dataset(args.dataset, split=args.split, streaming=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    with open(out_path, "w", encoding="utf-8") as handle:
        for idx, row in enumerate(ds):
            if written >= args.max_samples:
                break
            transcript = str(
                row.get("transcript") or row.get("text") or row.get("sentence") or ""
            ).strip()
            if not transcript:
                continue
            question, answer = _heuristic_qa_from_transcript(transcript)
            record = {
                "index": idx,
                "transcript": transcript,
                "romanized": devanagari_to_roman(transcript),
                "hindi_ratio": estimate_hindi_word_ratio(transcript),
                "qa_question": question,
                "qa_answer": answer,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1

    print(f"Wrote {written} multi-task metadata records to {out_path}")


if __name__ == "__main__":
    main()
