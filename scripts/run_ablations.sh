#!/usr/bin/env bash
set -euo pipefail

CONFIG_PATH="${1:-configs/full_overnight.yaml}"

echo "Running Zero-Shot Baseline..."
python scripts/run_diagnostic.py --max-samples 200 --out runs/ablation_zero_shot.json

echo "Running Static LoRA Baseline..."
python scripts/train.py --config "${CONFIG_PATH}" --arch-mode static_lora --output-dir runs/ablation_static_lora

echo "Running Utterance-Level Zipper-LoRA Baseline..."
python scripts/train.py --config "${CONFIG_PATH}" --arch-mode utterance_zipper --output-dir runs/ablation_utterance_zipper

echo "Running SwitchHyper-Ultravox (Proposed)..."
python scripts/train.py --config "${CONFIG_PATH}" --arch-mode switch_hyper --output-dir runs/ablation_switch_hyper

echo "All ablations finished."
