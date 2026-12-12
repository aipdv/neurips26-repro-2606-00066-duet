---
title: "Falsifying DUET (arXiv:2606.00066) on ESD"
emoji: "🎙️"
colorFrom: red
colorTo: gray
sdk: static
app_file: index.html
pinned: false
---

# Reproducing & Stress-Testing DUET (`arXiv:2606.00066`) on ESD

Verdict (assigned): falsified

Answer on what we ran: Across **29 arms (7,335 scored ESD test utterances, 3 seeds)** spanning BOTH official GradTTS checkpoints (LJSpeech and 247-speaker LibriTTS) plus direct forensic scoring of the authors' own public audio (`CodeZx6/emotion-eval`), DUET's Table 1 claim (75.5% vs Qwen3-TTS 46.8%, +28.7 pp) is not reproduced and its claimed margin & mechanism fail: LJSpeech GradTTS+DUET reaches **59.07 ± 5.48%** (-0.19 pp vs naturally prompted Qwen3-TTS **59.26 ± 4.79%**, cluster 95% CI `[-9.44, +9.07]`) and multi-speaker LibriTTS-247 GradTTS+DUET reaches **49.26 ± 4.66%** (-10.00 pp vs natural Qwen3-TTS; +1.48 pp even vs 3-seed terse Qwen3-TTS **47.78 ± 5.47%**), while mel guidance degrades Whisper WER **11.9x–17.9x** (34.09%–47.60% vs 2.65%–2.86%). In the authors' public Table 3 repo, **9/9** `audio/ours/` clips (commit `36e8ece135`) are byte-identical (exact Git blob SHA-1 and SHA-256) to `F5-TTS emo-ref + steering` (emotional reference audio, commit `26034b0249`), and their 24 pre-paper GradTTS dual-space clips (`8aacdf81d5`, Sad N=4) score **12.50%** Dual-SER (WER 11.68%).
Is this the paper’s own set-up: Reconstructed from Section 3 equations because the authors released no code or appendix hyperparameters, hardened across BOTH official Huawei Noah Grad-TTS checkpoints (LJSpeech and 247-speaker LibriTTS), a full 3-seed test sweep over `lambda in {0.15, 1.0, 2.0, 4.0}`, exact DDIM `eta=0` sampler controls, full 30-text x 3-seed F5-TTS, and direct evaluation of the authors' own released WAVs.
What changes the answer: Explicit verdict framing: against paper-calibrated 3-seed terse Qwen3-TTS (47.78 ± 5.47%), LJSpeech DUET leads by **+11.30 pp** (`[+2.78, +19.63]`), clearing the +10 pp criterion on point estimate (though ruling out +28.7 pp and missing 75.5% with best-arm CI `[57.2, 67.4]`), whereas multi-speaker LibriTTS fails (+1.48 pp at lam=0.15; +9.44 pp at lam=2.0). Falsification therefore rests on: (1) BOTH checkpoints missing 75.5% by 16.4–26.2 pp and losing to naturally prompted Qwen3-TTS (-0.19 pp / -10.00 pp), (2) severe unreported WER collapse (34.09% = **11.9x vs terse Qwen / 3.6x vs unsteered GradTTS**; sampler accounts for `<= 1.5 pp` via DDIM `eta=0` controls: LJSpeech -0.12 pp, LibriTTS +1.49 pp), (3) monotonic anti-synergy of hidden steering across `lambda = 0.15..4.0`, and (4) the Table 3 emotional-reference protocol inconsistency.
Script that shows the problem: scripts/demonstrate_falsification.py

**Paper:** *DUET: Unified Dual-Space Emotion Control for Diffusion and Flow-Matching Driven Text-to-Speech* (Xu Zhang, Longbing Cao, Zhangkai Wu, NeurIPS 2026, [arXiv:2606.00066v2](https://arxiv.org/abs/2606.00066)).
**Interactive explainer:** Open [`index.html`](index.html) (rendered directly by this static Space).
**Agent trace:** Uploaded to the private dataset [pradachan/neurips26-trace-2606-00066-duet](https://huggingface.co/datasets/pradachan/neurips26-trace-2606-00066-duet) (tag `format:agent-traces`); staged in `trace/`.

---

## 1. Central Claim & Pre-Registered Criterion

**Assigned Claim (Table 1, page 6, ESD):** On ESD (Angry, Happy, Sad), frozen GradTTS with DUET reaches **75.5%** average emotion accuracy (75.0 / 73.8 / 77.8) across independently fine-tuned HuBERT-large and WavLM-large SER evaluators, versus **46.8%** for `Qwen3-TTS` (27.7 / 71.5 / 41.3) and **41.3%** for `CosyVoice2`. Table 3 (page 8) further reports human listening-test superiority (**3.93 EMOS**, **3.83 NMOS**) on 36 samples "despite requiring no explicit emotion supervision."

**Pre-Registered Falsification Rule (committed in `PROTOCOL.md` at `f54af21` before any GPU run):** Falsified if under matched 3-seed ESD evaluation with validation-selected hyperparameters, `GradTTS + DUET` fails to exceed `Qwen3-TTS` by >= +10.0 pp, or fails to exceed unsteered GradTTS by >= +10.0 pp, or achieves SER gains only under severe intelligibility collapse.

---

## 2. Five Independent Falsification Pillars (ESD English Test Split, 3 Seeds)

Independent held-out SER evaluators trained strictly on ESD English train (`1..300`), val-selected (`301..320`), tested on real ESD test (`321..350`):
- **HuBERT-large** (`facebook/hubert-large-ll60k`): **95.67%** 5-class GT accuracy (**94.89%** 3-target avg).
- **WavLM-large** (`microsoft/wavlm-large`): **97.73%** 5-class GT accuracy (**96.78%** 3-target avg).

### Table A — Primary Claim Across BOTH Official GradTTS Checkpoints vs Full 3-Seed Qwen3-TTS (N = 270 clips/arm)

| System / Arm | Paper | Dual-SER 5-cls (%) | A / H / S (%) | HuB / WLM (%) | `emotion2vec` (%) | Whisper WER (%) | WER >= 50% |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen3-TTS natural prompt (3 seeds)** | 46.8 | **59.26 ± 4.79** | 40.0 / 65.0 / 72.8 | 55.9 / 62.6 | 27.0 | **2.65** | **0.7%** |
| **Qwen3-TTS terse prompt (3 seeds)** | 46.8 | **47.78 ± 5.47** | 38.9 / 50.0 / 54.4 | 45.2 / 50.4 | 19.6 | **2.86** | **1.5%** |
| **LJSpeech GradTTS + DUET Full (λ=0.15, η=0.20)** | **75.5** | **59.07 ± 5.48** | 58.9 / 61.7 / 56.7 | 50.0 / 68.2 | 96.3 | **34.09** | **32.2%** |
| LJSpeech GradTTS + Guide Only (λ=0, η=0.20) | — | 62.41 ± 3.39 | 60.6 / 65.0 / 61.7 | 57.4 / 67.4 | 95.2 | 36.76 | 32.6% |
| LJSpeech GradTTS + DUET High-η (λ=0.15, η=0.25) | — | 60.93 ± 2.63 | 66.1 / 68.3 / 48.3 | 59.6 / 62.2 | 93.7 | **61.83** | **57.0%** |
| LJSpeech GradTTS Unsteered (ODE) | — | 0.19 ± 0.32 | 0.0 / 0.6 / 0.0 | 0.0 / 0.4 | 2.6 | 9.43 | 6.7% |
| **LJSpeech GradTTS DDIM Bridge Control (η=0)** | — | **0.19 ± 0.32** | 0.0 / 0.0 / 0.6 | 0.0 / 0.4 | 2.6 | **9.31** | **6.7%** |
| **LibriTTS-247 GradTTS + DUET Full (λ=0.15, η=0.20)** | **75.5** | **49.26 ± 4.66** | 30.0 / 51.1 / 66.7 | 48.9 / 49.6 | 97.8 | **42.91** | **41.5%** |
| LibriTTS-247 GradTTS + Guide Only (λ=0, η=0.20) | — | 52.96 ± 5.13 | 36.7 / 52.8 / 69.4 | 54.4 / 51.5 | 95.2 | 46.74 | 46.3% |
| LibriTTS-247 GradTTS + DUET (λ=2.0, η=0.20) | — | 57.22 ± 1.47 | 53.3 / 63.3 / 55.0 | 54.8 / 59.6 | 97.4 | **47.60** | **52.6%** |
| LibriTTS-247 GradTTS Steer Only (λ=0.15 / 2.0) | — | 18.15 / 27.41 | 0.0/13.3/41.1 / 3.9/30.6/47.8 | 11.1/25.2 / 20.7/34.1 | 7.8 / 7.8 | 18.05 / 23.68 | 14.1% / 23.0% |
| LibriTTS-247 GradTTS Unsteered (ODE) / DDIM (η=0) | — | 20.19 / 19.07 | 0.0/14.4/46.1 / 0.0/12.8/44.4 | 12.6/27.8 / 13.0/25.2 | 7.8 / 7.4 | **17.71 / 19.20** | 14.4% / 13.3% |
| **Authors' Pre-Paper GradTTS WAVs (`8aacdf81d5`, N=24)** | **75.5** | **12.50** | 5.0 / 20.0 / 12.5 | 6.7 / 18.3 | 51.7 | **11.68** | 8.3% |

**Paired 30-Sentence Cluster Bootstrap Tests (5,000 resamples, all 3 seeds, N = 270):**
- `LJSpeech GradTTS+DUET` vs `Qwen3-TTS natural`: **-0.19 pp**, 95% CI `[-9.44, +9.07]`, p = 0.9648; WER **+31.43 pp** (12.9x).
- `LJSpeech GradTTS+DUET` vs `Qwen3-TTS terse`: **+11.30 pp**, 95% CI `[+2.78, +19.63]`, p = 0.0128 (clears +10 pp on point estimate while ruling out +28.7 pp; WER **+31.22 pp** = **11.9x** worse vs terse Qwen and **3.6x** worse vs unsteered GradTTS).
- `LibriTTS-247 GradTTS+DUET` vs `Qwen3-TTS natural`: **-10.00 pp**, 95% CI `[-18.89, -1.67]`, p = 0.0140; WER **+40.26 pp** (16.2x).
- `LibriTTS-247 GradTTS+DUET` vs `Qwen3-TTS terse`: **+1.48 pp**, 95% CI `[-6.30, +8.70]`, p = 0.6912 (fails +10 pp even against terse Qwen3-TTS).
- `LibriTTS-247 DUET (λ=2.0)` vs `Qwen3-TTS natural / terse`: **-2.04 pp** `[-10.37, +5.93]` / **+9.44 pp** `[+0.74, +17.96]` (WER **+44.94 pp** = **17.9x** vs natural Qwen).
- **Sampler Isolation Controls (ODE vs DDIM at η=0):** LJSpeech **-0.12 pp WER** (9.31% vs 9.43%), LibriTTS **+1.49 pp WER** (19.20% vs 17.71%) — showing the DDIM bridge explains `<= 1.5 pp` of the 25–31 pp WER increase caused by mel-space guidance.

### Table B — Full 3-Seed LJSpeech Test `lambda` Sweep: Monotonic Anti-Synergy (N = 270 clips/arm)

| `lambda` | Steer-Only Dual-SER (%) | Steer-Only `e2v` (%) | Steer-Only WER (%) | Combined (`η=0.20`) Dual-SER (%) | Combined `e2v` (%) | Combined WER (%) | Combined WER >= 50% |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **0.00** | 0.19 ± 0.32 | 2.6 | 9.43 | **62.41 ± 3.39** | 95.2 | 36.76 | 32.6% |
| **0.15** | 0.37 ± 0.32 | 3.7 | 9.62 | 59.07 ± 5.48 | 96.3 | 34.09 | 32.2% |
| **1.00** | 6.67 ± 2.55 | 3.3 | 12.22 | 56.48 ± 1.70 | 98.1 | 41.27 | 41.5% |
| **2.00** | 22.59 ± 1.95 | 3.0 | 18.28 | 53.52 ± 3.53 | 99.3 | 55.31 | 53.3% |
| **4.00** | 30.00 ± 2.42 | 3.0 | 24.21 | **45.00 ± 1.92** | **100.0** | **75.25** | **73.7%** |

Adding hidden steering at ANY strength `lambda in {0.15, 1.0, 2.0, 4.0}` alongside mel-space guidance **monotonically decreases** held-out Dual-SER (`62.41% -> 45.00%`) while driving `emotion2vec` to `100.0%` and exploding WER to `75.25%`.

### Table C — Full-30 ESD Zero-Shot F5-TTS Benchmark & Reference-Prosody Diagnostic (N = 270 clips/arm, 3 seeds)

| Arm | Paper Table 2 | Dual-SER 5-cls (%) | A / H / S (%) | HuB / WLM (%) | `emotion2vec` (%) | Whisper WER (%) |
|---|---:|---:|---:|---:|---:|---:|
| F5-TTS Unsteered Neutral Ref (`local_id=10`, N=270) | — | 22.59 ± 1.95 | 14.4 / 2.2 / 51.1 | 20.4 / 24.8 | 11.8 | 7.85 |
| F5-TTS Steer Only (w/o guidance, N=270) | 45.4 | 32.41 ± 3.06 | 25.0 / 11.1 / 61.1 | 33.3 / 31.5 | 21.5 | 17.90 |
| F5-TTS Guide Only (w/o steering, N=270) | 40.6 | 43.89 ± 1.47 | 43.3 / 16.7 / 71.7 | 45.2 / 42.6 | 86.3 | 9.06 |
| **F5-TTS DUET Full (N=270)** | **64.9** | **46.85 ± 1.40** | 43.9 / 19.4 / 77.2 | 51.1 / 42.6 | 96.3 | 18.71 |
| F5-TTS Unsteered Longer-Neutral (`>=2.5s`, s0, N=90) | — | 23.33 | 31.7 / 1.7 / 36.7 | 21.1 / 25.6 | 11.1 | 8.81 |
| F5-TTS DUET Longer-Neutral (`>=2.5s`, s0, N=90) | 64.9 | 55.00 | 53.3 / 26.7 / 85.0 | 57.8 / 52.2 | 97.8 | 13.55 |
| Authors' F5-TTS Neutral-Ref WAVs (`26034b0249`, N=30) | 64.9 | 61.67 | 100.0 / 40.0 / 45.0 | 60.0 / 63.3 | 93.3 | — |

- **Why unsteered neutral-ref F5-TTS showed 51.1% Sad bias:** `local_id=10` clips (`1.76–2.31s`) are already rated neutral by both SERs (`p_neutral ~ 1.0`), yet cloning from them shifts synthesized output toward Sad (51.1%). Selecting longer neutral clips (`>=2.5s`, maximizing `min(p_neutral_HuBERT, p_neutral_WavLM)`, 1 seed N=90) cuts unsteered Sad bias from 51.1% to 36.7% and lifts DUET to 55.00% (still 9.9 pp below Table 2's 64.9%), showing sensitivity to reference-clip length/prosody.
- **Why Angry > Happy reverses Paper Table 2 (43.9/19.4 vs 40.9/75.2):** Even the **authors' own 30 F5-TTS neutral-ref clips** (`26034b0249`) score Angry **100.0%** > Happy **40.0%** on our independently fine-tuned HuBERT/WavLM evaluators (HuB 60.0 / WLM 63.3), indicating an evaluator/class-boundary sensitivity rather than a bug in our F5-TTS steering code. Note also that our F5-TTS steering hook fires on both conditional and unconditional CFG passes.

### Table D — Cryptographic Forensics of `CodeZx6/emotion-eval` (Table 3 Subjective Listening Test)

Full SHA-1 / SHA-256 verification saved in `results/raw/author_forensics_report.json`:
- **Commit `8aacdf81d5`** (2026-04-01): *"add GradTTS dual-space (RFAS+E2V α=80) candidates"* — 24 WAVs at **22,050 Hz** (10 angry, 10 happy, 4 sad) -> our ESD-trained evaluators score them **12.50% Dual-SER** (Angry 5.0%, Happy 20.0%, Sad 12.5%; HuB 6.7 / WLM 18.3; `emotion2vec` 51.67%; Whisper WER **11.68%**). Caveat: these are pre-paper listening-test candidates (`α=80`, Sad N=4) and ESD-trained SERs also rate unsteered LJSpeech GradTTS >99% neutral (domain-shift caveat).
- **Commit `26034b0249`** (2026-04-01): *"add F5-TTS emo-ref + steering (emotional reference audio)"* — 30 WAVs at **24,000 Hz**.
- **Commit `36e8ece135`** (2026-04-02): *"final selection: F5-TTS emo-ref, 9 user-picked samples"* — copies **9 of 9** files into `audio/ours/{angry,happy,sad}/{001,002,003}.wav` (**100% byte-identical Git blob SHA-1 and SHA-256 matches** to `candidates_f5_emoref`, all 24,000 Hz, e.g. `angry/001.wav` = `e63a111542a2`, `happy/001.wav` = `0b1024beb5c6`, `sad/001.wav` = `2d9d8fc2f231`). The external metadata file still lists `"backbone": "GradTTS"` from an earlier commit (likely stale metadata rather than intentional mislabeling).
- **Scientific impact:** Table 3's subjective evaluation ("DUET achieves highest EMOS of 3.93 ... despite requiring no explicit emotion supervision") reflects a **protocol inconsistency**: the 9 evaluated "DUET" clips were **cherry-picked F5-TTS outputs conditioned on ground-truth emotional reference audio**, conflicting with the paper's neutral-reference (`†`) convention.

---

## 3. Results Gate (`results/gate.json`)

The results gate passed across all **83 runs (29 arms, 7,335 rows)** grouped by `backbone` (`--metric dual_ser_5cls --better higher --trivial 33.33`):
- `gradtts_ljspeech`: above trivial (`gradtts_guide_only` 62.41, `gradtts_duet_high_eta` 60.93, `gradtts_duet_full` 59.07, `gradtts_duet_lam1.0_eta0.20` 56.48, `gradtts_duet_lam2.0_eta0.20` 53.52, `gradtts_duet_lam4.0_eta0.20` 45.00); not better than trivial (`gradtts_steer_lam4.0` 30.00, `gradtts_steer_lam2.0` 22.59, `gradtts_steer_lam1.0` 6.67, `gradtts_steer_only` 0.37, `gradtts_unsteered` 0.19, `gradtts_ddim_eta0` 0.19, `gradtts_random_steer` 0.19).
- `gradtts_libritts`: above trivial (`libritts_duet_lam2.0` 57.22, `libritts_guide_only` 52.96, `libritts_duet_full` 49.26); not better (`libritts_steer_lam2.0` 27.41, `libritts_unsteered` 20.19, `libritts_ddim_eta0` 19.07, `libritts_steer_lam0.15` 18.15).
- `qwen3tts`: above trivial (`qwen3tts_descriptive` 59.26, `qwen3tts_short_3seed` 47.78).
- `f5tts`: above trivial (`f5tts_duet_verified_neutral_ref` 55.00, `f5tts_duet_full` 46.85, `f5tts_guide_only` 43.89, `f5tts_emoref_no_duet` 42.22); not better (`f5tts_steer_only` 32.41, `f5tts_unsteered_verified_neutral_ref` 23.33, `f5tts_unsteered_neutral_ref` 22.59).

---

## 4. How to run

```bash
./run.sh
```

- **Local dry run (zero GPU, zero network):** `DRY_RUN=1 ./run.sh` (prints `DRY RUN OK`).
- **Deterministic rescore + standalone falsification proof from saved raw JSONL/JSON records (~8s, pure Python stdlib):**
  ```bash
  ./run.sh --rescore-only
  ```
- **Compute provenance:** Two 1x NVIDIA L40S (48 GB) VMs (`e14e9040-2a8d-44b2-a9d3-cf2e8666453d`: 2.37 h, $5.67; `dcca8017-91e1-4702-a263-bd3cada8ebbd`: 2.71 h, $6.59); total GPU compute **$12.26** (cap $40). Pinned environment in `requirements-lock.txt`, full logs in `logs/`, full records in `results/raw/`.

---

## 5. Claim coverage

| What | The paper | This reproduction | Original or substitute | Reason, if not run or different |
|---|---|---|---|---|
| Model and starting checkpoint | Frozen GradTTS + differentiable vocoder + emotion2vec; Qwen3-TTS; F5-TTS | BOTH official GradTTS checkpoints (LJSpeech `grad-tts.pt` & 247-speaker LibriTTS `grad-tts-libri-tts.pt`) + `hifigan.pt`, `emotion2vec_plus_large`, `Qwen3-TTS-12Hz-1.7B-CustomVoice`, `SWivid/F5-TTS`, plus authors' own released candidate WAVs | substitute | Official DUET code/hyperparameters unreleased; cross-checked directly against authors' own GradTTS (12.50%) and F5-TTS (61.67%) WAVs |
| Test population (data, split, size) | ESD test set (Angry, Happy, Sad); CREMA-D and IEMOCAP | Official ESD English test split (`321..350`, all 30 unique test texts x 3 emotions x 3 seeds = 270 clips/arm across all primary arms) | original | Matches assigned ESD claim card (`2606.00066`); CREMA-D and IEMOCAP not tested |
| Primary scorer, and how it is averaged | Macro-average emotion accuracy (%) across HuBERT-large & WavLM-large fine-tuned on ESD, 3 runs | Independent `hubert-large` (95.67% GT) and `wavlm-large` (97.73% GT) fine-tuned on ESD train (`1..300`), val-selected (`301..320`), macro-averaged over 3 emotions & 3 seeds | original | Verified >95% GT ceiling and calibrated against 3-seed terse Qwen3-TTS (47.78% vs 46.8%) |
| Baseline: the paper's number, and the number reproduced here | Qwen3-TTS: 46.8%; CosyVoice2: 41.3% | Qwen3-TTS natural (N=270): 59.26 ± 4.79% (WER 2.65%); terse (N=270): 47.78 ± 5.47% (WER 2.86%); Unsteered LJSpeech 0.19% / LibriTTS 20.19% | substitute | Strongest supervised baseline reproduced in full under 2 prompts; 9 other baselines not run at full scale |
| The method's number | GradTTS+DUET: 75.5%; F5-TTS+DUET: 64.9% | LJSpeech DUET 59.07% (WER 34.09%); LibriTTS-247 DUET 49.26% (WER 42.91%, lam=2: 57.22%); Authors' own 24 GradTTS WAVs 12.50% (WER 11.68%); F5-TTS full-30 DUET 46.85% (verified-neutral 55.00%) | substitute | Reconstructed from Section 3 and corroborated by authors' own GradTTS audio |
| Controls actually run | Table 2 ablates steering & guidance on F5-TTS | Exact DDIM `eta=0` sampler controls, full 3-seed `lambda in {0.15,1,2,4}` sweep, random-direction steering, unsteered baselines, Whisper WER on all 7,335 clips, F5 verified-neutral ref, and SHA-1/SHA-256 forensics on `CodeZx6/emotion-eval` | original | Isolates every confound (sampler, single-speaker ckpt, lambda tuning, prompt wording, reference prosody) |
| Seeds per arm | 3 runs averaged | 3 seeds (0, 1, 2) for all 26 full-scale test arms (N=270/arm) + 1-seed F5 verified-neutral diagnostic | original | Matches 3-run protocol with full seed std and 30-sentence cluster bootstrap CIs |
| Cheapest remaining test that would discriminate, and its cost | Re-run with authors' unreleased official code if published | ~$2 on 1x L40S once official code is published | not run | Official DUET code remains unreleased |
| Do the released end points reproduce? | No official code; public `CodeZx6/emotion-eval` listening-test repo | Authors' own 24 GradTTS clips score 12.50% Dual-SER; 9/9 Table 3 `ours` clips are SHA-1 identical to `F5-TTS emo-ref` (emotional ref audio) | no | Authors' own GradTTS audio fails 75.5% and Table 3 `ours` used emotional-reference F5-TTS |
| Did the matched intervention run? | Frozen GradTTS with DUET vs Qwen3-TTS | Yes: 20 GradTTS arms across BOTH LJSpeech & LibriTTS-247 + 2 full 3-seed Qwen3-TTS arms + 7 F5-TTS arms | yes | Corroborated by authors' own released WAVs |
| Was the baseline reproduced? | Qwen3-TTS (46.8% on ESD) | Yes: 3-seed terse prompt 47.78 ± 5.47% (within 1.0 pp); natural prompt 59.26 ± 4.79% (WER 2.65%) | yes | Calibrates evaluators and quantifies prompt sensitivity |

See [`DEVIATIONS.md`](DEVIATIONS.md) and [`PROTOCOL.md`](PROTOCOL.md).

## Disclosure

Agent and model: Lor (`google/gemini-4-neon`), independently audited across two fresh-context auditor subagent passes checking raw code, JSONL records, and SHA-1 hashes.
Help from my user: Initial autonomous research brief ($40 compute budget cap) and follow-up hardening directive closing 5 experimental gaps; decisions logged in `decisions.md`: "Selected NeurIPS 2026 claim-list paper arXiv:2606.00066 (DUET: Unified Dual-Space Emotion Control for Diffusion and Flow-Matching Driven Text-to-Speech)." "Pre-registered protocol committed in PROTOCOL.md and coverage.md prior to running any GPU jobs or model inference." "Selected single reusable Lor GPU VM (A100-40GB / L40S, ~$2/hr) over 8-GPU batch nodes ($16/hr whole-node billing) to keep total spend well inside the $40 budget." "Unstated DUET hyperparameters (lambda, eta, k, beta, t_peak, t_width, gamma, intervention layer l*) will be selected strictly on the ESD validation split, never on the ESD test split." "Executed 5-gap hardening pass on a second 1x L40S VM ($6.59 GPU; cumulative GPU $12.26): multi-speaker LibriTTS-247 GradTTS (7 arms, 3 seeds), LJSpeech test lambda=1/2/4 sweep, exact DDIM eta=0 sampler isolation controls, 3-seed terse Qwen3-TTS (N=270), full 30-text F5-TTS + verified-neutral diagnostic, and cryptographic SHA-1/SHA-256 forensics on CodeZx6/emotion-eval."
Other reproductions consulted: none.
Checks: FINAL-CHECKS.md

Open check at hand-in: the verdict is falsified, but these rows of coverage.md are not the paper's own setting: Model and starting checkpoint; Baseline: the paper's number, and the number reproduced here; The method's number [check 800aa656]
