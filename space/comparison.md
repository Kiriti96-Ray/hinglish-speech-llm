The same 112 short clips were scored against their mixed Devanagari/Latin corpus transcripts. The 100 tutorial clips cover 26 MUCS speaker IDs. The 12 CoSHE conversation clips cover a small subset of everyday speech. These are existing dataset labels. Independent retranscription is pending.

| Clips | Model | Word error ↓ | Character error ↓ | Switch-word recall ↑ | English-term recall ↑ | Median time |
|---|---|---:|---:|---:|---:|---:|
| All 112 | SwitchHyper | 53.75% | 41.46% | 58.41% | 54.79% | 1.82 s |
| All 112 | Whisper turbo | 63.85% | 51.11% | 47.66% | 25.80% | 0.31 s |
| 100 tutorials | SwitchHyper | 47.89% | 37.12% | 64.89% | 61.96% | 1.76 s |
| 100 tutorials | Whisper turbo | 65.26% | 51.59% | 50.18% | 29.97% | 0.30 s |
| 12 conversations | SwitchHyper | 80.22% | 64.24% | 22.45% | 13.33% | 3.67 s |
| 12 conversations | Whisper turbo | 57.51% | 48.62% | 33.67% | 1.67% | 0.40 s |

SwitchHyper had lower word error on technical tutorials, its training domain. Whisper had lower word error on the short conversational subset and lower median latency on the Apple M5 Max. Whisper used Hindi transcription with greedy decoding. The scorer counts script changes as word errors, including English words written phonetically in Devanagari. Latencies include preprocessing and decoding after model loading on MPS. Public Space queue and upload times are excluded.

[Sampling and scoring](https://github.com/Kiriti96-Ray/hinglish-speech-llm/tree/main/benchmarks) · [Per-clip references, predictions and timings](https://github.com/Kiriti96-Ray/hinglish-speech-llm/blob/main/results/short-clip-comparison.json) · [MUCS-Hinglish](https://huggingface.co/datasets/dianavdavidson/MUCS-Hinglish) · [CoSHE-Eval](https://huggingface.co/datasets/soketlabs/CoSHE-Eval)
