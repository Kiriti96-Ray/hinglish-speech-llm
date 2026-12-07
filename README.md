# SwitchHyper for Hinglish speech recognition

SwitchHyper transcribes short clips that switch between Hindi and English. A router mixes three LoRA adapters for each audio chunk. An auxiliary network conditions the adapters on early acoustic features. The released checkpoint uses Whisper Small, a learned audio projector, and Qwen2.5-1.5B-Instruct. The Ultravox configs are a separate experimental option.

## Results

On 100 fresh tutorial clips, SwitchHyper scored **47.89% WER** and Whisper large-v3-turbo scored **65.26%**. On 12 short conversational clips, SwitchHyper scored **80.22%** and Whisper scored **57.51%**. Median latency across all clips on an Apple M5 Max was 1.82 s for SwitchHyper and 0.31 s for Whisper. [Full comparison](space/comparison.md) · [Reproduce the benchmark](benchmarks/README.md)

The best stage-two checkpoint reached **47.62% word error rate** on 60 MUCS-Hinglish clips used for checkpoint selection. It recovered 68.36% of words adjacent to Hindi–English switches and 61.45% of reference English terms. Stage two trained on 3,500 mixed-script examples for two epochs after multitask training on 2,000 examples. Translation and spoken QA have no dedicated release evaluation.

In three shorter runs on the same 1,500 training clips, static LoRA scored 95.37% WER, SwitchHyper 96.16%, and utterance-level routing 100.53%. Only SwitchHyper received the longer training schedule. [Research notes](PAPER_NOTES.md) · [Ablation scores](results/ablation_summary.json) · [Final checkpoint predictions](results/stage2-final.json)

## Run locally

Use Python 3.11 and run from the repository root. The checkpoint includes the trainable weights. The loader downloads the two base models on first use.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
hf download Kiriti-Ray/switchhyper-hinglish --local-dir runs/release
python scripts/infer.py --checkpoint runs/release --audio your-clip.wav --task mixed_asr
```

Use short clips (up to 12 seconds) and listen for dropped English words, incorrect numbers, and script changes. To reproduce training on Apple Silicon or run the synthetic tests:

```sh
python -m unittest discover -s tests -v
python scripts/train.py --config configs/full_overnight_ungated.yaml
python scripts/train.py --config configs/stage2_asr_aligned.yaml
python scripts/run_controlled_ablations.py --config configs/ablation_base.yaml
```

[Try the live comparison](https://huggingface.co/spaces/Kiriti-Ray/switchhyper-hinglish) · [Download the adapter](https://huggingface.co/Kiriti-Ray/switchhyper-hinglish)

Training audio and reference transcript excerpts come from [MUCS-Hinglish](https://huggingface.co/datasets/dianavdavidson/MUCS-Hinglish), prepared by Diana V. Davidson from the [MUCS 2021 challenge](https://www.openslr.org/104/). The dataset card identifies the material as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [original corpus](https://www.openslr.org/104/) lists CC BY-SA 4.0. Redistributed tutorial clips and associated references retain [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Predictions are model-generated. Base models: [Whisper Small](https://huggingface.co/openai/whisper-small) and [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct).
