# SwitchHyper-Ultravox: Research Notes & Observed Experimental Results

## 1. Problem & Motivation
Code-switched **Hinglish** speech alternates between Hindi (Devanagari morphology/phonology) and Indian-accented English inside single 4–12 second utterances. Static LoRA adapters—and utterance-level routing methods such as Zipper-LoRA—apply a single fixed adapter mixture across an entire clip, degrading on mid-sentence language transitions and English technical terms.

## 2. Architecture (`SwitchHyper-Ultravox`)
Implemented in [src/switch_hyper_ultravox](src/switch_hyper_ultravox):
- **Frozen Backbone:** `openai/whisper-small` audio encoder + `Qwen/Qwen2.5-1.5B-Instruct` causal LLM (`bfloat16` on Apple Silicon `mps`), with a trainable `SwiGLUMultimodalProjector` (`StackAudioFrames` with `stack_factor=8`).
- **3-Subspace LoRA + Sub-Utterance Chunk Router:** Decomposes adapted LLM projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`) into `Shared`, `Hindi`, and `Indic-English` rank-$r$ subspaces. `ChunkAcousticRouter` predicts per-chunk mixture weights $\alpha_t \in \Delta^2$ over stacked audio tokens, while a causal `token_router` mixes subspaces on generated text tokens.
- **Early-Layer Dialect Hypernetwork:** `EarlyLayerAccentHypernetwork` attention-pools early Whisper encoder states (`early_whisper_layer=4`) and emits factorized rank-2 modulation codes (`basis_dim=16`, zero-initialized output head `head_v`) in a single pass.
- **Auxiliary Objectives ([losses.py](src/switch_hyper_ultravox/losses.py)):** Subspace orthogonality (`Hindi` vs. `Indic-English`), weak routing supervision (Devanagari vs. Latin token targets + utterance Hindi word-ratio metadata), and KL load balancing.

## 3. Controlled Matched-Budget Ablation (`MUCS-Hinglish`, 3,000 steps from scratch)
All three models trained from the same pretrained backbones on the same `1,500` shuffled `dianavdavidson/MUCS-Hinglish` training clips (`mixed_asr`, `2` epochs, `grad_accum_steps=4`, `750` optimizer updates) and evaluated on the same `60` held-out test clips (`runs/ablation_summary.json`, `runs/ablation_comparison.png`).
*Note: `Static LoRA` uses `rank=24` (`49,019,904` trainable params) to match the total rank budget of `3 × rank=8` subspaces.*

| Architecture | Best WER ↓ | Best CER ↓ | Switch-Boundary Acc ↑ | English-Term Recall ↑ | Script Consistency ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Static LoRA (`r=24`)** | **0.9537** | 0.8043 | 9.25% | 3.91% | 100% |
| **Utterance Zipper-LoRA** | 1.0053 | 0.8310 | 2.09% | 0.00% | 100% |
| **SwitchHyper (Ours)** | 0.9616 | **0.7829** | **9.85%** | **6.15%** | 100% |

Static LoRA had the lowest WER. SwitchHyper had the lowest CER and the highest recall on switch-adjacent words and English terms. These are single-seed results on 60 clips used to select checkpoints. The script-consistency metric always returns 100% for mixed ASR.

## 4. Deep-Aligned `SwitchHyper` Run (`Stage 1 + Stage 2`, 11,000 steps)
Resuming `SwitchHyper` from Stage 1 (`runs/full_hinglish_mps/best`) into Stage 2 ASR-only alignment ([configs/stage2_asr_aligned.yaml](configs/stage2_asr_aligned.yaml), `3,500` clips × `2` epochs, `grad_accum_steps=4`, `projector_lr_mult=2.5`) on the same `60` held-out test clips:

| Stage-2 Milestone | WER ↓ | CER ↓ | Switch-Boundary Acc ↑ | English-Term Recall ↑ | Script Consistency ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `step=500` | 1.0040 | 0.8398 | 4.48% | 0.56% | 100% |
| `step=2,500` | 0.5489 | 0.4414 | 60.30% | 51.40% | 100% |
| **`step=5,000` (Best)** | **0.4762** | **0.3688** | **68.36%** | **61.45%** | **100%** |
| `step=7,000` (Final) | 0.5013 | 0.3984 | 64.48% | 61.45% | 100% |

## 5. Limitations & Next Steps for Submission
1. **Equal-Budget Long-Horizon Baselines:** `Static LoRA (r=24)` and `Utterance Zipper-LoRA` were compared at `3,000` cold-start steps; scaling those two baselines to `11,000` steps (or initializing all 3 from a shared pretrained projector such as `fixie-ai/ultravox-v0_5-llama-3_2-1b`) is needed for full-convergence comparison tables.
2. **Out-of-Domain Accent Evaluation:** Run `scripts/evaluate.py` against `ai4bharat/Svarah` and `ARTPARK-IISc/Vaani-transcription-part` to isolate the contribution of `EarlyLayerAccentHypernetwork`.
