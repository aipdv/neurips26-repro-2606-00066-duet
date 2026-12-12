#!/usr/bin/env bash
# One-command reproducible entry point for arXiv:2606.00066 (DUET) hardened reproduction & falsification.
#
# Modes:
#   DRY_RUN=1 ./run.sh        Verify all scripts and raw evidence locally (zero GPU, zero network).
#   ./run.sh --rescore-only   Deterministically rebuild results/summary.json, results/detailed_analysis.json,
#                             and results.json from results/raw/ and run scripts/demonstrate_falsification.py (~8s, pure stdlib).
#   ./run.sh                  Full end-to-end GPU pipeline (1x NVIDIA L40S / A100, ~5.1 hours total across all 29 arms).
set -euo pipefail

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  for f in src/prepare_esd.py src/setup_gradtts.py src/train_ser.py src/score_audio.py \
           src/emotion2vec_diff.py src/duet_gradtts.py src/val_sweep2.py src/hardening_gradtts.py \
           src/run_qwen3tts.py src/duet_f5tts.py src/audit_author_forensics.py src/build_summary.py \
           scripts/demonstrate_falsification.py \
           results/raw/test_records_gradtts_duet_full.jsonl \
           results/raw/test_records_libritts_duet_full.jsonl \
           results/raw/qwen3tts_descriptive_records.jsonl \
           results/raw/qwen3tts_short_3seed_records.jsonl \
           results/raw/author_forensics_report.json; do
    test -f "$f" || { echo "MISSING: $f"; exit 1; }
  done
  python3 -m py_compile src/prepare_esd.py src/setup_gradtts.py src/train_ser.py src/score_audio.py \
    src/emotion2vec_diff.py src/duet_gradtts.py src/val_sweep2.py src/hardening_gradtts.py \
    src/run_qwen3tts.py src/duet_f5tts.py src/audit_author_forensics.py src/build_summary.py \
    scripts/demonstrate_falsification.py
  echo "DRY RUN OK"
  exit 0
fi

if [[ "${1:-}" == "--rescore-only" ]]; then
  python3 src/build_summary.py
  python3 scripts/demonstrate_falsification.py
  exit 0
fi

echo "=== Full End-to-End GPU Hardened Reproduction of DUET (arXiv:2606.00066) ==="
mkdir -p work logs results/raw

echo "[1/9] Preparing official English ESD dataset (AbstractTTS/ESD_english)..."
python3 src/prepare_esd.py --out-dir work/esd 2>&1 | tee logs/prepare_esd.log

echo "[2/9] Setting up official Grad-TTS (LJSpeech + 247-speaker LibriTTS + HiFi-GAN)..."
python3 src/setup_gradtts.py
gdown 14JxcJJ4_t3p38YI2LPDXcinauk76Lj4g -O work/Speech-Backbones/Grad-TTS/checkpts/grad-tts-libri-tts.pt

echo "[3/9] Training independent held-out HuBERT-large and WavLM-large SER evaluators on ESD..."
python3 src/train_ser.py --backbone hubert-large --epochs 5 --batch-size 32 --grad-accum 1 --lr 3e-5 --head-lr 5e-4 --seed 42 --out-dir work/ser_models 2>&1 | tee logs/train_ser_hubert.log
python3 src/train_ser.py --backbone wavlm-large --epochs 5 --batch-size 32 --grad-accum 1 --lr 3e-5 --head-lr 5e-4 --seed 43 --out-dir work/ser_models 2>&1 | tee logs/train_ser_wavlm.log

echo "[4/9] Forensic audit of authors' CodeZx6/emotion-eval clips (SHA-1 proof + authors' 24 GradTTS & 30 F5 clips)..."
python3 src/audit_author_forensics.py --ser-dir work/ser_models --out-dir work/author_forensics --out-json results/raw/author_forensics_report.json 2>&1 | tee logs/author_forensics.log

echo "[5/9] LJSpeech Grad-TTS probing, ESD val calibration, main 6-arm test, DDIM eta=0 control, and lambda=1/2/4 sweep..."
python3 src/duet_gradtts.py --mode probe --n-probe 400 --n-timesteps 20 2>&1 | tee logs/gradtts_probe.log
python3 src/duet_gradtts.py --mode val_sweep --n-timesteps 20 2>&1 | tee logs/gradtts_val_sweep.log
python3 src/val_sweep2.py 2>&1 | tee logs/gradtts_val_sweep2.log
python3 src/duet_gradtts.py --mode test_main --n-timesteps 20 --steer-lambda 0.15 --guide-eta 0.20 --high-eta 0.25 --gamma 0.25 2>&1 | tee logs/gradtts_test_main.log
python3 src/hardening_gradtts.py --suite ljspeech_gaps --seeds 0,1,2 --out-dir work/hardening 2>&1 | tee logs/hardening_ljspeech.log

echo "[6/9] Multi-speaker LibriTTS-247 Grad-TTS probing & 7-arm 3-seed ESD test..."
python3 src/hardening_gradtts.py --suite libritts_full --seeds 0,1,2 --out-dir work/hardening 2>&1 | tee logs/hardening_libritts.log

echo "[7/9] Qwen3-TTS supervised baselines (3 seeds descriptive + 3 seeds terse, N=270 each)..."
python3 src/run_qwen3tts.py --instruct-style descriptive --seeds 0,1,2 --out-dir work/qwen3tts_descriptive 2>&1 | tee logs/qwen3tts_descriptive.log
python3 src/run_qwen3tts.py --instruct-style short --seeds 0,1,2 --out-dir work/qwen3tts_short_3seed 2>&1 | tee logs/qwen3tts_short_3seed.log

echo "[8/9] Zero-shot F5-TTS full 30 ESD test texts x 3 seeds (270/arm) + verified-neutral-ref diagnostic..."
python3 src/duet_f5tts.py --n-test-texts 30 --seeds 0,1,2 --steer-lambda 0.15 --guide-eta 0.15 --verified-neutral-diag --out-dir work/f5tts_full30 2>&1 | tee logs/f5tts_full30.log

echo "[9/9] Building deterministic 29-arm summary and running standalone falsification proof..."
python3 src/build_summary.py
python3 scripts/demonstrate_falsification.py
