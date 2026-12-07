"""Prepare a deterministic short, mixed-script benchmark and keep audio local."""

import collections
import concurrent.futures
import hashlib
import io
import json
import random
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq
import requests
from huggingface_hub import HfFileSystem, snapshot_download
from scipy.io import wavfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from switch_hyper_ultravox.data import resample_audio_to_16k

OUT = ROOT / "runs" / "comparison"
MUCS = "dianavdavidson/MUCS-Hinglish"
COSHE = "soketlabs/CoSHE-Eval"
MUCS_REV = "3c66ee127a7b0e0a746d4df1002858567135edc1"
COSHE_REV = "82809be5178adebee3d993cec875bb22563154aa"


def mixed(text):
    return re.search(r"[a-zA-Z]", text) and re.search(r"[\u0900-\u097f]", text)


def save_clip(raw, clip_id, domain, reference, speaker, row_index, write=True):
    rate, data = wavfile.read(io.BytesIO(raw))
    if not 0.5 <= len(data) / rate <= 12:
        return None
    if data.dtype != np.int16:
        raise ValueError(f"Unexpected PCM format for {clip_id}: {data.dtype}")
    mono = resample_audio_to_16k(data.astype("float32") / 32768, rate)
    name = f"{domain}-{clip_id}.wav"
    if Path(name).name != name:
        raise ValueError("Invalid dataset filename")
    path = OUT / name
    buffer = io.BytesIO()
    wavfile.write(buffer, 16000, (mono.clip(-1, 32767 / 32768) * 32768).round().astype("int16"))
    content = buffer.getvalue()
    if write:
        path.write_bytes(content)
    return dict(file=name, id=clip_id, domain=domain, reference=reference,
                speaker=speaker, row_index=row_index, seconds=len(mono) / 16000,
                sha256=hashlib.sha256(content).hexdigest())


def prepare_tutorials():
    cache = snapshot_download(MUCS, repo_type="dataset", revision=MUCS_REV, allow_patterns=["data/test*.parquet"])
    speakers = collections.defaultdict(list)
    excluded = set()
    prior = json.loads((ROOT / "results/stage2-final.json").read_text())["samples"]
    prior_text = {r["reference"] for r in prior}
    seen = set()
    index = 0
    for shard in sorted((Path(cache) / "data").glob("test*.parquet")):
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=8):
            for r in batch.to_pylist():
                idx = index
                index += 1
                speaker = r["speaker_id"]
                ref = r["transcript"].strip()
                if idx < 200:
                    excluded.add(speaker)
                    continue
                if speaker in excluded or ref in prior_text or ref in seen or not mixed(ref):
                    continue
                clip = save_clip(r["audio"]["bytes"], r["segment_id"], "tutorial", ref, speaker, idx, write=False)
                if clip:
                    seen.add(ref)
                    speakers[speaker].append(clip)
    rng = random.Random(42)
    groups = list(speakers.values())
    rng.shuffle(groups)
    for group in groups:
        rng.shuffle(group)
    selected = []
    while len(selected) < 100:
        available = [group for group in groups if group]
        if not available:
            raise RuntimeError("Too few eligible tutorial clips")
        for group in available:
            selected.append(group.pop())
            if len(selected) == 100:
                break
    wanted = {row["id"]: row for row in selected}
    for shard in sorted((Path(cache) / "data").glob("test*.parquet")):
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=8, columns=["segment_id", "audio"]):
            for source in batch.to_pylist():
                row = wanted.get(source["segment_id"])
                if row:
                    save_clip(source["audio"]["bytes"], row["id"], row["domain"], row["reference"],
                              row["speaker"], row["row_index"])
    return selected


def candidate_rows(shard_index):
    fs = HfFileSystem()
    path = f"datasets/{COSHE}@{COSHE_REV}/data/eval-{shard_index:05}-of-00019.parquet"
    with fs.open(path, "rb", block_size=65536) as stream:
        rows = pq.ParquetFile(stream).read(columns=["audio_file_name", "transcription"]).to_pylist()
    return rows


def prepare_conversations():
    # Read text columns first. Fetch the viewer WAV only for candidate short clips.
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=Retry(
        total=5, backoff_factor=2, status_forcelist=[429, 502, 503, 504])))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        shards = list(pool.map(candidate_rows, range(19)))
    selected = []
    index = 0
    for shard in shards:
        for row in shard:
            row_index = index
            index += 1
            ref = row["transcription"].strip()
            if not mixed(ref) or len(ref.split()) > 40:
                continue
            params = dict(dataset=COSHE, config="default", split="eval", offset=row_index, length=1)
            response = session.get("https://datasets-server.huggingface.co/rows", params=params, timeout=90)
            response.raise_for_status()
            viewer_row = response.json()["rows"][0]["row"]
            url = viewer_row["audio"][0]["src"]
            if COSHE_REV not in url or viewer_row["audio_file_name"] != row["audio_file_name"]:
                raise ValueError("Dataset viewer does not match the pinned source")
            response = session.get(url, timeout=90)
            response.raise_for_status()
            clip = save_clip(response.content, Path(row["audio_file_name"]).stem,
                             "conversation", ref, None, row_index)
            if clip:
                selected.append(clip)
    return selected


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        tutorials = pool.submit(prepare_tutorials)
        conversations = pool.submit(prepare_conversations)
        rows = tutorials.result() + conversations.result()
    (OUT / "manifest.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
    print(collections.Counter(r["domain"] for r in rows))
