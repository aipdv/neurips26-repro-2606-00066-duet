# Final Hardened Status & Publish Checklist — arXiv:2606.00066 (DUET)

## 1. Executive Summary & Verdict

- **Paper Tested:** *DUET: Unified Dual-Space Emotion Control for Diffusion and Flow-Matching Driven Text-to-Speech* (Xu Zhang, Longbing Cao, Zhangkai Wu, NeurIPS 2026, `arXiv:2606.00066v2`, official NeurIPS 2026 ML Intern Repro Hackathon claim list ID `2606.00066`).
- **Pre-Registration Commit:** `f54af21960ea25859c014013bac880392f447535` (`PROTOCOL.md`, `coverage.md`, `DECISIONS.md`, `decisions.md`), committed before any GPU run.
- **Verdict (Assigned Claim, Table 1 ESD + Table 3 Forensic Finding):** **FALSIFIED** (29 arms, 7,335 scored ESD test utterances across 3 seeds, independently audited twice by fresh-context subagents).
  - **Honest verdict framing:** Against naturally prompted `Qwen3-TTS` (**59.26 ± 4.79%**), BOTH official GradTTS checkpoints fail outright (LJSpeech **59.07 ± 5.48%**, diff **-0.19 pp**, cluster 95% CI `[-9.44, +9.07]`; 247-speaker LibriTTS **49.26 ± 4.66%**, diff **-10.00 pp**, cluster CI `[-18.89, -1.67]`). Against paper-calibrated 3-seed terse `Qwen3-TTS` (**47.78 ± 5.47%**), LibriTTS still fails (`+1.48 pp`, CI `[-6.30, +8.70]`; `+9.44 pp` at `lambda=2.0`), while LJSpeech clears `+10 pp` on point estimate (`+11.30 pp`, CI `[+2.78, +19.63]`, ruling out `+28.7 pp`) ONLY via mel-space guidance that degrades Whisper WER **11.9x** (34.09% vs 2.86%; 32.2% of clips WER >= 50%). Every GradTTS arm misses the claimed 75.5% by >=13 pp (best arm CI `[57.2, 67.4]`), adding hidden steering monotonically lowers LJSpeech Dual-SER (`62.41% -> 45.00%`), exact DDIM `eta=0` controls bound sampler WER impact to `<= 1.5 pp`, and **9/9** Table 3 `audio/ours/` clips are cryptographically byte-identical (SHA-1/SHA-256) to `F5-TTS emo-ref` (emotional reference audio).

## 2. All 5 Hardening Gaps Closed (Traced to Saved Raw JSONL/JSON & Logs)

1. **Multi-Speaker LibriTTS-247 GradTTS (`grad-tts-libri-tts.pt`, 7 arms x 270 clips, 3 seeds):**
   - Generation-time probing across 10 LibriTTS speakers (400 clips): 276 neutral, 87 happy, 33 sad, **4 angry** (`mid_block2` emo probe 53.1%, spk probe 100.0%, `|cos| = 0.0715`).
   - `libritts_unsteered` **20.19%** (WER 17.71%), `libritts_ddim_eta0` **19.07%** (WER 19.20%), `libritts_steer_lam0.15` **18.15%** (WER 18.05%), `libritts_steer_lam2.0` **27.41%** (Angry 3.9%, WER 23.68%), `libritts_guide_only` **52.96%** (WER 46.74%), `libritts_duet_full` **49.26 ± 4.66%** (WER 42.91%, -10.00 pp vs Qwen natural, +1.48 pp vs Qwen terse), `libritts_duet_lam2.0` **57.22 ± 1.47%** (WER 47.60%, -2.04 pp vs Qwen natural, +9.44 pp vs Qwen terse).
2. **Full 3-Seed LJSpeech Test `lambda` Sweep (`lambda in {0.15, 1.0, 2.0, 4.0}`, N=270/arm):**
   - Steer-only (`eta=0`): `0.19%` (lam=0) -> `0.37%` (0.15) -> `6.67%` (1.0) -> `22.59%` (2.0) -> `30.00%` (4.0, Angry 2.2%, `e2v` flat 3.0%, WER 24.21%).
   - Combined with mel guidance (`eta=0.20`): **monotonic anti-synergy** — `62.41%` (lam=0, WER 36.76%) -> `59.07%` (0.15, WER 34.09%) -> `56.48%` (1.0, WER 41.27%) -> `53.52%` (2.0, WER 55.31%) -> `45.00%` (4.0, WER **75.25%**, `e2v` **100.0%**).
3. **Full 3-Seed Terse-Prompt Qwen3-TTS (N=270) & Paired 30-Sentence Cluster CIs:**
   - `qwen3tts_short_3seed`: **47.78 ± 5.47%** (A/H/S 38.9/50.0/54.4, HuB/WLM 45.2/50.4, WER 2.86%) — calibrates paper's 46.8% within 1.0 pp.
   - `qwen3tts_descriptive`: **59.26 ± 4.79%** (A/H/S 40.0/65.0/72.8, HuB/WLM 55.9/62.6, WER 2.65%).
4. **Sampler WER Isolation (`eta=0` DDIM Bridge) & Full-30 F5-TTS Benchmark:**
   - LJSpeech ODE **9.43%** vs DDIM(`eta=0`) **9.31%** (**-0.12 pp**); LibriTTS ODE **17.71%** vs DDIM(`eta=0`) **19.20%** (**+1.49 pp**). Sampler accounts for `<= 1.5 pp` of the 25–31 pp WER increase.
   - Full-30 F5-TTS (N=270/arm, 3 seeds): Unsteered **22.59%** (A/H/S 14.4/2.2/51.1, WER 7.85%), Steer-only **32.41%** (paper 45.4%), Guide-only **43.89%** (paper 40.6%), Full DUET **46.85%** (A/H/S 43.9/19.4/77.2, HuB/WLM 51.1/42.6, WER 18.71%, paper 64.9%). Longer neutral references (`>=2.5s`, s0 N=90) reduce unsteered Sad bias from 51.1% to 36.7% and lift DUET to 55.00% (WER 13.55%).
5. **Cryptographic Forensics on `CodeZx6/emotion-eval` (`results/raw/author_forensics_report.json`):**
   - **9/9** `audio/ours/` clips (commit `36e8ece135`, all 24 kHz) are **byte-identical (exact Git blob SHA-1 and SHA-256)** to `audio/candidates_f5_emoref/` (commit `26034b0249`: *"add F5-TTS emo-ref + steering (emotional reference audio)"*), exposing a protocol inconsistency in Table 3 while `selection_metadata.json` still lists GradTTS from an earlier commit.
   - Authors' 24 pre-paper `GradTTS dual-space (alpha=80)` WAVs (commit `8aacdf81d5`, 22.05 kHz, Sad N=4) score **12.50%** Dual-SER (A/H/S 5.0/20.0/12.5, HuB/WLM 6.7/18.3, `e2v` 51.7%, WER 11.68%, noted with ESD-SER domain-shift caveat); authors' 30 F5-TTS neutral-ref WAVs (`26034b0249`) score **61.67%** with the same Angry > Happy profile (100.0/40.0/45.0).

## 3. Compute Provenance & Total Spend

- **Pass 1 GPU VM:** `e14e9040-2a8d-44b2-a9d3-cf2e8666453d` (`duet-repro-l40s`, 1x NVIDIA L40S 48GB, 2.37 h) = **$5.67** — `VM_STATE_DELETED`.
- **Pass 2 Hardening GPU VM:** `dcca8017-91e1-4702-a263-bd3cada8ebbd` (`duet-hardening-l40s`, 1x NVIDIA L40S 48GB, 2.71 h) = **$6.59** (cap: $15) — `VM_STATE_DELETED`.
- **Total GPU Compute Spend:** **$12.26** (project cap: $40.00).
- **Running VMs:** None (`lor vm list` = `{"vms": []}`).
- **Lor Credit Balance:** Started at **$99.87**, final balance **$70.11** (total $29.76 across GPU compute + all LLM sessions + 2 independent auditor subagents).

## 4. Verification Proofs & File Paths

- **Project Repository:** `/home/p09m21/repro-duet-2606.00066`
- **Verified Parentless Hand-in Commit (`branch handin`):** `6e31a95c7d7cded9b4b4a4d352d0953336e0a885` (114 files, 26.4 MB)
- **Staged Ready-to-Publish HF Space Export:** `/home/p09m21/staged_hf_space/handin-export-6e31a95c7d7c-2qvclpvp`
- **Verification Checks:**
  - Fresh-context independent audits: `276aca7d-b8c4-5fd2-958f-14917b187d9b` (Pass 1) and `0c4c3616-02f4-5bc5-9286-0186a5418de1` (Pass 2) — all catches fixed.
  - `tools/results_gate.py`: `GATE PASSED: no problem found in 83 row(s)` (29 arms, 7,335 rows).
  - `tools/final_checks.py --me 'not known'`: `NO PROBLEM FOUND, WITH 1 OPEN CHECK(S) DISCLOSED: 22 check(s) passed, 3 not checked, 0 file(s) not inspected, 0 as written.`
  - `DRY_RUN=1 ./run.sh` in fresh clone: `DRY RUN OK`; bit-for-bit export rescore: `EXPORT_RESCORE_IDENTICAL: SAME`.
  - Visual verification of `index.html`: inspected in Lor light (1280px), Lor dark (728px, 390px), and bare Chromium (1440x900 across all 3 interactive tabs) with zero console errors.
- **Private Files Kept Out of Public Space Hand-in:**
  - `/home/p09m21/repro-duet-2606.00066/AUTHOR_EMAIL_DRAFT.md` (NOT sent)
  - `/home/p09m21/repro-duet-2606.00066/STATUS.md`

## 5. Exact Steps Left for You to Publish (Deadline Dec 13, 2026 23:59 AoE)

Nothing has been posted, emailed, or uploaded publicly.

```bash
export HF_USER="<your-hf-username>"
export TRACE_REPO="$HF_USER/neurips26-trace-2606-00066-duet"
export SPACE_REPO="$HF_USER/neurips26-repro-2606-00066-duet"
export HANDIN_SHA="6e31a95c7d7cded9b4b4a4d352d0953336e0a885"
export EXPORT_DIR="/home/p09m21/staged_hf_space/handin-export-6e31a95c7d7c-2qvclpvp"

# 1. Authenticate privately and create private repos
hf auth login
hf repos create "$TRACE_REPO" --repo-type dataset --private
hf repos create "$SPACE_REPO" --repo-type space --sdk static --private

# 2. Upload cleaned trace dataset (tag format:agent-traces), inspect, then make public
hf upload "$TRACE_REPO" "$EXPORT_DIR/trace" . --repo-type dataset
# hf repos settings "$TRACE_REPO" --repo-type dataset --public

# 3. Publish verified Space commit via make_handin.py, inspect, then make public
cd /home/p09m21/repro-duet-2606.00066
python3 tools/make_handin.py --publish "$SPACE_REPO" "$HANDIN_SHA" --replace
# hf repos settings "$SPACE_REPO" --repo-type space --public
```

Then submit on `https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-submission-form` (arXiv `2606.00066`, verdict `falsified`, categories **Falsification** + **Explainer**, takeaway written in your own words).
