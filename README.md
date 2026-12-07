# SwitchHyper: Sub-Utterance Acoustic Routing & Dialect Hyper-Adaptation for Hinglish Speech LLMs

[![Hugging Face Space](https://img.shields.io/badge/HF%20Space-Live%20Demo-blue)](https://huggingface.co/spaces/Kiriti-Ray/switchhyper-hinglish)
[![Hugging Face Model](https://img.shields.io/badge/HF%20Model-Kiriti--Ray%2Fswitchhyper--hinglish-yellow)](https://huggingface.co/Kiriti-Ray/switchhyper-hinglish)
[![Apple Silicon MPS](https://img.shields.io/badge/Apple%20Silicon-PyTorch%20MPS%20(bfloat16)-green)](#hardware--apple-silicon-design)
[![License: MIT / CC BY-SA 4.0 Data](https://img.shields.io/badge/Code-Open%20Research-lightgrey)](#datasets-licensing--attribution)

**SwitchHyper** is a parameter-efficient Speech LLM architecture built for **mid-sentence Hindi–English (Hinglish) code-switching**. Instead of applying a single static LoRA adapter or selecting one fixed adapter blend per entire utterance (such as utterance-level Zipper-LoRA), SwitchHyper dynamically mixes **three decoupled LoRA subspaces (`Shared`, `Hindi`, `Indic-English`) per audio chunk** and conditions the LLM in a single forward pass using an **early-layer Whisper dialect hypernetwork**.

Trained locally in `bfloat16` on Apple Silicon (`PyTorch MPS`, freezing `openai/whisper-small` and `Qwen/Qwen2.5-1.5B-Instruct` while updating only `55.8M` parameters / `3.3%` of total weights), SwitchHyper achieves **47.89% WER** on 100 unseen `MUCS-Hinglish` tutorial clips (vs. **65.26% WER** for `openai/whisper-large-v3-turbo`) and doubles English-term recall (**61.96% vs. 29.97%**), while surfacing clear out-of-domain gaps on casual conversational speech (**80.22% WER** on `CoSHE-Eval`).

> **[Try the live side-by-side Space](https://huggingface.co/spaces/Kiriti-Ray/switchhyper-hinglish)** · **[Download the adapter (`Kiriti-Ray/switchhyper-hinglish`)](https://huggingface.co/Kiriti-Ray/switchhyper-hinglish)** · **[112-clip benchmark breakdown](space/comparison.md)** · **[Research notes](PAPER_NOTES.md)**

---

## Table of Contents
1. [Motivation: Why Standard Speech LLMs Fail on Hinglish](#motivation-why-standard-speech-llms-fail-on-hinglish)
2. [Architecture Deep Dive](#architecture-deep-dive)
3. [Multi-Objective Training Losses](#multi-objective-training-losses)
4. [Benchmark Results & Ablations](#benchmark-results--ablations)
5. [Visual Evidence: Sub-Utterance Routing vs. Utterance Collapse](#visual-evidence-sub-utterance-routing-vs-utterance-collapse)
6. [Qualitative Hinglish Examples](#qualitative-hinglish-examples)
7. [Honest Limitations & v2 Roadmap](#honest-limitations--v2-roadmap)
8. [Quickstart: Inference, Training & Live TensorBoard](#quickstart-inference-training--live-tensorboard)
9. [Repository Structure](#repository-structure)
10. [Datasets, Licensing & Attribution](#datasets-licensing--attribution)

---

## Motivation: Why Standard Speech LLMs Fail on Hinglish

Real-world Indian speech flips between **Hindi** (Devanagari phonology and morphology) and **Indian-accented English** inside a single 4–12 second clip:
> *"notes view प्रत्येक slide में notes जोड़ने की सुविधा देता है..."*

Standard Speech LLM adaptation recipes fail on three fronts:
1. **Static & Utterance-Level Adapter Bottlenecks:** Standard LoRA applies identical low-rank updates to all tokens in a clip. Utterance-level routers (like Zipper-LoRA) compute a single mixing weight vector per sentence—which fails when language flips mid-clause, often collapsing onto the dominant Hindi subspace (**0.00% English-term recall** in our controlled 3,000-step baseline).
2. **Acoustic/Accent Normalization Loss:** Deep Whisper encoder layers normalize away speaker-specific vocal tract, cadence, and regional accent features that early layers preserve.
3. **Uncontrolled Script Drift:** Prompting a Speech LLM without script constraints causes erratic oscillation between Devanagari phonetic spellings (e.g., `"सिस्टम"`) and Latin English words (`"system"`).

---

## Architecture Deep Dive

SwitchHyper wraps a frozen Whisper encoder (`openai/whisper-small`), a trainable multimodal frame-stacking projector (`SwiGLUMultimodalProjector`), and a frozen causal LLM (`Qwen/Qwen2.5-1.5B-Instruct`)—while remaining drop-in compatible with pretrained `fixie-ai/ultravox-v0_5-llama-3_2-1b` checkpoints via PyTorch forward hooks ([`SwitchHyperUltravoxWrapper`](src/switch_hyper_ultravox/wrapper.py)).

```mermaid
flowchart LR
    A["16 kHz Mono Audio<br/>(Whisper Mel 80xT)"] --> B["Frozen Whisper-small Encoder<br/>(d_audio = 768)"]
    B -->|"Early Layer 4 Hook"| C["EarlyLayerAccentHypernetwork<br/>(Attn Pool -> MLP -> Factorized c_u, c_v)"]
    B -->|"Final Layer (active_frames)"| D["StackAudioFrames (8x)<br/>+ SwiGLUMultimodalProjector (6144 -> 1536)"]
    D --> E["ChunkAcousticRouter<br/>(Per-chunk α_t in Δ^2)"]
    D --> F["Projected Audio Tokens"]
    E -->|"torch.where audio mask"| G["SwitchHyperLoRALinear<br/>(q_proj, k_proj, v_proj, o_proj)"]
    C -->|"Single-pass rank-2 ΔW_acc"| G
    F --> H["Frozen Qwen2.5-1.5B-Instruct<br/>+ 3-Subspace LoRA (Shared | Hindi | Indic-English)"]
    G --> H
```

### Core Components ([`modules.py`](src/switch_hyper_ultravox/modules.py), [`whisper_qwen.py`](src/switch_hyper_ultravox/whisper_qwen.py), [`wrapper.py`](src/switch_hyper_ultravox/wrapper.py))

1. **Ungated Multimodal Backbone (`WhisperQwenSpeechLLM`):**
   * `WhisperAudioTower` wraps `openai/whisper-small` (exposing `.layers` for early-layer hooks) and slices encoder outputs to the active utterance prefix `ceil(enc_len / stack_factor) * stack_factor`, cutting sequence padding overhead on short clips.
   * `SwiGLUMultimodalProjector` uses `StackAudioFrames(stack_factor=8)` to pack 8 consecutive 20 ms Whisper frames (`160 ms` per stacked token) and projects `768 × 8 = 6144` features into `Qwen2.5-1.5B-Instruct` (`d_llm = 1536`) via `LayerNorm -> SwiGLU -> LayerNorm`.
2. **3-Subspace LoRA + Sub-Utterance Chunk Router (`SwitchHyperLoRALinear` & `ChunkAcousticRouter`):**
   * Adapted attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`) maintain **three decoupled rank-8 LoRA subspaces**:
     * **Subspace 0 (`Shared`):** Cross-lingual spoken syntax and general instruction-following.
     * **Subspace 1 (`Hindi`):** Hindi phonology and Devanagari morphology.
     * **Subspace 2 (`Indic-English`):** Indian-accented English vocabulary and technical terms.
   * On **audio token positions**, `ChunkAcousticRouter` predicts per-chunk softmax weights $\alpha_t \in \Delta^2$ directly from projected audio embeddings and splices them out-of-place into the sequence via `torch.where(audio_mask, audio_alpha, token_alpha)`.
   * On **text/generated token positions**, a causal `token_router(x)` predicts per-token subspace mixtures during both teacher forcing and autoregressive decoding.
3. **Single-Pass Factorized Dialect Hypernetwork (`EarlyLayerAccentHypernetwork`):**
   * Attention-pools masked early Whisper encoder states (`early_whisper_layer=4`) into an utterance speaker/accent embedding, then projects it through a lightweight MLP into compact factorized basis coefficients $(c_u, c_v)$ of shape `(B, num_targets, 2, r_a=2, basis_dim=16)`.
   * Each wrapped LLM layer combines $(c_u, c_v)$ with small per-module basis banks `(accent_basis_in, accent_basis_out)` to form a **rank-2 speaker/accent delta** in a single forward pass—requiring **zero test-time gradient steps**.
   * Output head `head_v` is zero-initialized so training starts identically from pretrained weights while receiving non-zero gradients on step 1.
4. **Unified Ablation Modes:**
   All four architecture modes run through the same `SwitchHyperLoRALinear` implementation controlled by `--arch-mode`:
   * `zero_shot`: Frozen backbone with no adapters.
   * `static_lora`: Single LoRA subspace (tested at `rank=24` to match `3 × rank=8` parameter capacity).
   * `utterance_zipper`: 3 subspaces mixed by a single broadcast utterance-level vector `utterance_alpha`.
   * `switch_hyper`: Full sub-utterance chunk routing + token routing + early-layer accent hypernetwork.

---

## Multi-Objective Training Losses

Implemented in [`src/switch_hyper_ultravox/losses.py`](src/switch_hyper_ultravox/losses.py):

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{LM}} + \lambda_{\text{ortho}}\mathcal{L}_{\text{ortho}} + \lambda_{\text{route}}\mathcal{L}_{\text{route}} + \lambda_{\text{balance}}\mathcal{L}_{\text{balance}}$$

| Loss Term | Stage-2 Weight | Purpose |
| :--- | :---: | :--- |
| **`L_LM`** | `1.00` | Causal cross-entropy over assistant response tokens (prompt & padding masked with `-100`). |
| **`L_ortho`** | `0.05` | Penalizes squared Frobenius overlap $\|\hat{A}_{\text{hi}}\hat{A}_{\text{en}}^\top\|_F^2$ so Hindi and Indic-English subspaces remain orthogonal. |
| **`L_route`** | `0.20` | Weak supervision combining (1) token-level script BCE (Devanagari $\rightarrow$ Hindi, Latin $\rightarrow$ Indic-English, leaving `Shared` unconstrained) and (2) clip-level MSE matching mean predicted audio Hindi share to `MUCS-Hinglish` Hindi word-ratio metadata. |
| **`L_balance`** | `0.02` | KL regularizer keeping batch-mean audio routing near uniform to prevent single-subspace collapse. |

---

## Benchmark Results & Ablations

### 1. 112-Clip Comparison vs. `openai/whisper-large-v3-turbo` ([`space/comparison.md`](space/comparison.md), [`results/short-clip-comparison.json`](results/short-clip-comparison.json))

All 112 clips (`100` unseen `MUCS-Hinglish` tutorial clips across 26 speaker IDs excluded from the 60-clip dev split + `12` mixed-script conversational clips from `soketlabs/CoSHE-Eval`) were scored on **Apple M5 Max (`PyTorch MPS`)** against mixed Devanagari/Latin corpus transcripts with greedy 96-token decoding.

| Evaluation Subset | Model | Word Error (WER) ↓ | Character Error (CER) ↓ | Switch-Boundary Acc ↑ | English-Term Recall ↑ | Median Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **All 112 clips** | **SwitchHyper** | **53.75%** | **41.46%** | **58.41%** | **54.79%** | 1.82 s |
| All 112 clips | Whisper large-v3-turbo | 63.85% | 51.11% | 47.66% | 25.80% | **0.31 s** |
| **100 Tutorials (`MUCS`)** | **SwitchHyper** | **47.89%** | **37.12%** | **64.89%** | **61.96%** | 1.76 s |
| 100 Tutorials (`MUCS`) | Whisper large-v3-turbo | 65.26% | 51.59% | 50.18% | 29.97% | **0.30 s** |
| 12 Conversations (`CoSHE`) | SwitchHyper | 80.22% | 64.24% | 22.45% | **13.33%** | 3.67 s |
| **12 Conversations (`CoSHE`)** | **Whisper large-v3-turbo** | **57.51%** | **48.62%** | **33.67%** | 1.67% | **0.40 s** |

*Note: Whisper ran Hindi transcription (`language="hi"`); the scorer penalizes script mismatches (including English words written phonetically in Devanagari by Whisper). Real-time factor across all 112 clips was `0.308` for SwitchHyper vs. `0.047` for Whisper turbo.*

### 2. Stage-2 Alignment Progression (`60` Held-Out `MUCS-Hinglish` Clips)

Stage 1 ([`configs/full_overnight_ungated.yaml`](configs/full_overnight_ungated.yaml)) trained `55,763,668` trainable parameters across 4,000 steps (`grad_accum=16`, 4 tasks, reaching `0.9716` WER). Stage 2 ([`configs/stage2_asr_aligned.yaml`](configs/stage2_asr_aligned.yaml)) resumed from Stage 1's best checkpoint with `grad_accum=4` (`1,750` optimizer updates over `7,000` steps), `2.5×` projector LR (`5e-4`), `shuffle_buffer=1000`, and strict `mixed_asr` supervision:

| Stage-2 Step | WER ↓ | CER ↓ | Switch-Boundary Acc ↑ | English-Term Recall ↑ | Script Consistency ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `500` | `1.0040` | `0.8398` | `4.48%` | `0.56%` | `100%` |
| `1,000` | `0.8135` | `0.6686` | `33.13%` | `29.61%` | `100%` |
| `2,500` | `0.5489` | `0.4414` | `60.30%` | `51.40%` | `100%` |
| **`5,000` (Released Best)** | **`0.4762`** | **`0.3688`** | **`68.36%`** | **`61.45%`** | **`100%`** |
| `6,000` | `0.5185` | `0.4160` | `64.78%` | **`62.57%`** | `100%` |
| `7,000` (Final) | `0.5013` | `0.3984` | `64.48%` | `61.45%` | `100%` |

### 3. Controlled Matched-Budget Ablations (`3,000` Steps from Scratch, [`results/ablation_summary.json`](results/ablation_summary.json))

To isolate architectural differences under identical cold-start compute, all three variants trained from scratch on the exact same `1,500` shuffled `MUCS-Hinglish` clips (`3,000` steps / `750` optimizer updates, `mixed_asr`) and evaluated on the same `60` test clips. `Static LoRA` used `rank=24` (`49,019,904` trainable params) to match the rank capacity of `3 × rank=8`:

| Architecture | Best WER ↓ | Best CER ↓ | Switch-Boundary Acc ↑ | English-Term Recall ↑ | Script Consistency ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Static LoRA (`r=24`, 1 subspace)** | **0.9537** | 0.8043 | 9.25% | 3.91% | 100% |
| **Utterance Zipper-LoRA (clip-level $\alpha$)** | 1.0053 | 0.8310 | 2.09% | 0.00% | 100% |
| **SwitchHyper (Ours: chunk $\alpha_t$ + hypernet)** | 0.9616 | **0.7829** | **9.85%** | **6.15%** | 100% |

---

## Visual Evidence: Sub-Utterance Routing vs. Utterance Collapse

![3-Way Controlled Ablation Comparison](assets/ablation_comparison.png)

* **Why Utterance Zipper-LoRA lost all English terms (`0.00%` recall):** Without chunk-level routing and weak code-switch supervision, its clip-level router collapsed onto `~1.00` Hindi across every audio frame (left), whereas **SwitchHyper** learns crisp mid-utterance shifts between `Hindi` (`0.68–0.88`) and `Indic-English` (`0.50–0.61`) across the 52 stacked audio chunks (right):*

| Utterance Zipper-LoRA Collapse (Cold-Start Ablation) | SwitchHyper Sub-Utterance Routing (Stage 2 Best/Final) |
| :---: | :---: |
| ![Utterance Zipper-LoRA Collapse](assets/router_zipper_collapse.png) | ![SwitchHyper Sub-Utterance Routing](assets/router_aligned.png) |

---

## Qualitative Hinglish Examples

From [`results/stage2-final.json`](results/stage2-final.json) and [`results/short-clip-comparison.json`](results/short-clip-comparison.json):

### In-Domain Tutorial Clips (`MUCS-Hinglish`)
* **Ref:** `notes view प्रत्येक slide में notes जोड़ने की सुविधा देता है जोकि प्रस्तुतिकरण के वक्त नज़र नहीं the`  
  **SwitchHyper:** `notes view प्रत्येक slide में notes जोड़ने की सुविधा देता है जिसकी प्रस्तुतिकरण के विपरीत नहीं आती`
* **Ref:** `यहाँ हम अपने ऑपरेटिंग सिस्टम के रूप में gnu/linux और लिबरऑफिस वर्जन 334 का उपयोग कर रहे हैं`  
  **SwitchHyper:** `यहाँ हम अपने operating system के रूप में gnu linux और libreoffice version 314 का प्रयोग कर चुके हैं`
* **Ref:** `* भारत सरकार के एमएचआरडी के आईसीटी के माध्यम से राष्ट्रीय साक्षरता mission द्वारा समर्थित है`  
  **SwitchHyper:** `भारत सरकार के mrd के itc के माध्यम से राष्ट्रीय साक्षरता mission द्वारा समर्थित है`  
  *(Compare Whisper turbo: `भर्द सरकार के MHRD के ICT के माध्यम से राष्ट्रिय साक्षरता मिशन द्वारा समर्थित है। इस मिशन पर अधिक ज`)*

### Out-of-Domain Conversational Failure (`CoSHE-Eval`)
* **Ref:** `तेरी रामायण का रावण हूं मैं अगर अवनी के लिए नहीं आया ना मैं तो singham असली मराठा नहीं`  
  **SwitchHyper:** `यह रामायण निकलने का रूप में आता है अगर रहीनी के लिए नहीं आ रमन हूँ तो सिग्नमेंट सभी मौजूद हॉगी का सब`

---

## Honest Limitations & v2 Roadmap

If you deploy or test this checkpoint on casual microphone audio today, it will noticeably lag behind `whisper-large-v3-turbo` outside technical lectures because of four clear, fixable factors:

1. **Single-Domain Training Data:** 100% of training audio came from `dianavdavidson/MUCS-Hinglish` (studio-recorded IIT Bombay Spoken Tutorials). As a result, unseen casual/noisy speech drifts toward tutorial phrasing.
2. **Cold-Start Projector Scale:** `SwiGLUMultimodalProjector` was randomly initialized and saw only ~3,500 clips (~5 hours) of Stage-2 speech—far below the hundreds of hours normally used to align speech encoders to LLMs.
3. **Small Acoustic Front-End & Coarse Frame Stacking:** Uses `openai/whisper-small` (`d=768`) and `stack_factor=8` (`160 ms`/token), which blurs rapid conversational consonant transitions compared to `openai/whisper-large-v3-turbo` (`d=1280`) or `stack_factor=4` (`80 ms`/token).
4. **Greedy Decoding & Raw Mic Gain:** [`runtime.py`](src/switch_hyper_ultravox/runtime.py) currently uses greedy decoding (`num_beams=1`, `do_sample=False`) with `no_repeat_ngram_size=3`, and [`space/app.py`](space/app.py) passes unnormalized microphone amplitudes.

### Recommended v2 Upgrades
* **Multi-Corpus Conversational Mixture:** Pre-cache a balanced 15k–30k clip dataset mixing **`agarwalayushi/hinglish`**, **`ai4bharat/IndicVoices`** (`hindi` conversational/extempore), **`ai4bharat/Svarah`** (regional Indian English), and **`dianavdavidson/MUCS-Hinglish`**.
* **Stronger Backbone (`whisper-large-v3-turbo` + `stack_factor=4`, or Pretrained `Ultravox-1B`):** Either run Stage-1 projector alignment on `openai/whisper-large-v3-turbo` + `Qwen2.5-1.5B` with 80 ms frame stacking, or train `SwitchHyper` directly on `fixie-ai/ultravox-v0_5-llama-3_2-1b` ([`configs/full_overnight.yaml`](configs/full_overnight.yaml)) once gated `Llama-3.2-1B-Instruct` access is approved.
* **Inference Improvements:** Add DC-offset + peak amplitude normalization and beam search (`num_beams=3`–`4` without `no_repeat_ngram_size=3`).
* **Full-Horizon Baselines & Accent Eval:** Extend `Static LoRA (r=24)` and `Utterance Zipper-LoRA` ablations to the full 11,000-step budget and evaluate `EarlyLayerAccentHypernetwork` zero-shot on unseen regional districts (`Svarah` / `Vaani`).

---

## Quickstart: Inference, Training & Live TensorBoard

### 1. Environment Setup (Python 3.11+, Apple Silicon MPS or CUDA/CPU)
No `bitsandbytes` dependency is required—frozen backbones run natively in `torch.bfloat16` on Apple Silicon `mps`.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Run Inference Using the Released Checkpoint
```sh
hf download Kiriti-Ray/switchhyper-hinglish --local-dir runs/release
python scripts/infer.py \
  --checkpoint runs/release \
  --audio your-clip.wav \
  --task mixed_asr \
  --plot-router router_plot.png
```
Supported `--task` modes: `mixed_asr` (Devanagari + Latin), `roman_asr` (all-Latin Hinglish), `en_translate`, and `spoken_qa` (note: translation and spoken QA were only included in Stage 1 and have no dedicated release benchmark).

### 3. Hardware & Apple Silicon Design
On a 48 GB Apple Silicon MacBook Pro (`mps`, `bfloat16`):
* `Whisper-small` (`~88M` encoder) + `Qwen2.5-1.5B-Instruct` (`~1.54B`) + `55.8M` trainable weights occupy minimal unified memory with `batch_size=1` + gradient accumulation.
* Streaming uses Hugging Face `datasets` with `Audio(decode=False)` and `scipy.io.wavfile` / `soundfile` decoding—avoiding `torchcodec` installation issues in `datasets >= 4.0`.

### 4. Reproduce Training, Live TensorBoard, & Ablations
```sh
# 1. Offline unit & end-to-end synthetic tests (5/5 passing in ~3s)
python -m unittest discover -s tests -v

# 2. Stage-1 multitask training (launches TensorBoard live at http://127.0.0.1:6006/)
python scripts/train.py --config configs/full_overnight_ungated.yaml --launch-tensorboard

# 3. Stage-2 ASR-aligned refinement resuming from Stage 1 best checkpoint
python scripts/train.py --config configs/stage2_asr_aligned.yaml --launch-tensorboard

# 4. Controlled 3-way matched-budget ablations (Static LoRA r=24 vs Zipper-LoRA vs SwitchHyper)
python scripts/run_controlled_ablations.py --config configs/ablation_base.yaml
python scripts/compare_ablations.py

# 5. Reproduce the 112-clip SwitchHyper vs. Whisper large-v3-turbo benchmark
python benchmarks/prepare.py
python benchmarks/run.py switchhyper
python benchmarks/run.py whisper
python benchmarks/review.py
```

---

## Repository Structure

```text
hinglish-speech-llm/
├── assets/                          # Tracked figures for documentation
├── benchmarks/                      # 112-clip MUCS + CoSHE benchmark suite (prepare, run, review)
├── configs/
│   ├── mini_mps_ungated.yaml        # 120-clip Whisper-small + Qwen2.5-1.5B MPS smoke run
│   ├── full_overnight_ungated.yaml  # Stage-1 4,000-step multi-task MPS config
│   ├── stage2_asr_aligned.yaml      # Stage-2 7,000-step ASR-aligned resume config (best 0.4762 WER)
│   ├── ablation_base.yaml           # Shared 1,500-clip / 3,000-step controlled ablation config
│   ├── mini_mps.yaml                # Experimental Ultravox-1B mini config (requires HF Llama-3.2 access)
│   └── full_overnight.yaml          # Experimental Ultravox-1B overnight config
├── results/
│   ├── short-clip-comparison.json   # Full per-clip 112-sample benchmark predictions & timings
│   ├── stage2-final.json            # Stage-2 60-clip evaluation output
│   └── ablation_summary.json        # 3-way controlled cold-start ablation metrics
├── scripts/
│   ├── train.py                     # MPS/CUDA/CPU trainer with differential LRs, --resume-from, TensorBoard
│   ├── evaluate.py                  # Checkpoint evaluation + router plotting
│   ├── infer.py                     # Single-WAV CLI inference + router trajectory plot
│   ├── run_controlled_ablations.py  # Runs Static LoRA (r=24), Zipper-LoRA, and SwitchHyper sequentially
│   ├── compare_ablations.py         # Aggregates metrics & generates ablation comparison chart
│   ├── prepare_tasks.py             # Generates multi-task Hinglish JSONL metadata
│   └── run_diagnostic.py            # Zero-shot Ultravox/Speech-LLM diagnostic script
├── space/                           # Hugging Face Gradio Space app (app.py, comparison.md, examples/)
├── src/switch_hyper_ultravox/
│   ├── config.py                    # SwitchHyperConfig dataclass & YAML loader
│   ├── modules.py                   # SwitchHyperLoRALinear, ChunkAcousticRouter, EarlyLayerAccentHypernetwork
│   ├── whisper_qwen.py              # WhisperAudioTower, StackAudioFrames, SwiGLUMultimodalProjector, WhisperQwenSpeechLLM
│   ├── wrapper.py                   # SwitchHyperUltravoxWrapper (forward hooks & adapter serialization)
│   ├── losses.py                    # Orthogonality, weak routing supervision, & KL load-balance losses
│   ├── data.py                      # Streaming HF loaders, audio decoder/resampler, Devanagari transliterator, collator
│   ├── metrics.py                   # WER/CER, switch-boundary accuracy, English-term recall, script consistency
│   ├── runtime.py                   # Device/dtype helpers, model loader, transcribe(), evaluate_samples()
│   ├── comparison.py                # Hub loaders for SwitchHyper adapter & Whisper baseline
│   └── viz.py                       # Router trajectory & ablation bar plotting
├── tests/
│   └── test_end_to_end_offline.py   # Offline unit & synthetic end-to-end integration test suite
├── PAPER_NOTES.md                   # Concise research summary & ablation analysis
└── requirements.txt                 # Dependencies (no bitsandbytes)
```

---

## Datasets, Licensing & Attribution

* **Tutorial Training & Benchmark Data:** Audio and mixed-script transcripts from [MUCS-Hinglish](https://huggingface.co/datasets/dianavdavidson/MUCS-Hinglish), prepared by Diana V. Davidson from the [MUCS 2021 challenge (OpenSLR 104)](https://www.openslr.org/104/). The dataset card lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), while the original OpenSLR 104 corpus lists [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Redistributed demo excerpts in `space/examples/` retain CC BY-SA 4.0.
* **Conversational Benchmark Subset:** Selected 12 clips from [Soket Labs CoSHE-Eval](https://huggingface.co/datasets/soketlabs/CoSHE-Eval) ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)).
* **Base Models:** [`openai/whisper-small`](https://huggingface.co/openai/whisper-small), [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), and baseline [`openai/whisper-large-v3-turbo`](https://huggingface.co/openai/whisper-large-v3-turbo).
* **Predictions:** All transcripts shown in benchmarks and the Space are model-generated outputs.
