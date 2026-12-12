# Decisions (hf-repro-helper record)

- 2026-12-10: Selected NeurIPS 2026 claim-list paper arXiv:2606.00066 (DUET: Unified Dual-Space Emotion Control for Diffusion and Flow-Matching Driven Text-to-Speech). Pivoted from off-list zero-shot voice-cloning speaker-similarity-vs-GT because hackathon rules mandate papers from the official NeurIPS 2026 claim list and prior benchmarks (ClonEval, TTSDS2, RVCBench) already examine voice-cloning speaker-similarity flaws.
- 2026-12-10: Pre-registered protocol committed in PROTOCOL.md and coverage.md prior to running any GPU jobs or model inference.
- 2026-12-10: Selected single reusable Lor GPU VM (A100-40GB / L40S, ~$2/hr) over 8-GPU batch nodes ($16/hr whole-node billing) to keep total spend well inside the $40 budget.
- 2026-12-10: Unstated DUET hyperparameters (lambda, eta, k, beta, t_peak, t_width, gamma, intervention layer l*) will be selected strictly on the ESD validation split, never on the ESD test split.
- 2026-12-11: Executed 5-gap hardening pass on a second 1x L40S VM ($6.59 GPU; cumulative GPU $12.26): multi-speaker LibriTTS-247 GradTTS (7 arms, 3 seeds), LJSpeech test lambda=1/2/4 sweep, exact DDIM eta=0 sampler isolation controls, 3-seed terse Qwen3-TTS (N=270), full 30-text F5-TTS + verified-neutral diagnostic, and cryptographic SHA-1/SHA-256 forensics on CodeZx6/emotion-eval.
