# Pre-Registered Reproduction & Falsification Protocol — arXiv:2606.00066 (DUET)

**Written and committed on:** 2026-12-10 (prior to any model training, inference, or scoring)

## 1. Claim Card

- **Paper:** *DUET: Unified Dual-Space Emotion Control for Diffusion and Flow-Matching Driven Text-to-Speech* (Xu Zhang, Longbing Cao, Zhangkai Wu, NeurIPS 2026, `arXiv:2606.00066v2`).
- **Hackathon Claim List ID:** `2606.00066` (Audio / Text-to-Speech).
- **Claim, in one sentence:** On the ESD test set (target emotions Angry, Happy, Sad), frozen GradTTS with DUET (training-free dual-space emotion control: hidden-state steering + vocoder-backpropagated `emotion2vec` mel-space guidance) reaches 75.5% average emotion accuracy across two held-out SER models (HuBERT-large and WavLM-large), versus 46.8% for the strongest supervised emotional TTS baseline (Qwen3-TTS) and 41.3% for CosyVoice2.
- **Where it is in the paper:** Table 1, page 6; Section 4.1–4.2, pages 5–6; component ablation on F5-TTS in Table 2, page 7; representation analysis in Figures 1–2, pages 2 & 7.
- **Metric, unit, and aggregation:** Emotion classification accuracy (%, higher is better) = fraction of generated utterances classified as the target emotion, macro-averaged across two independently fine-tuned held-out SER evaluators (`facebook/hubert-large-ll60k` and `microsoft/wavlm-large`, fine-tuned on ESD train/val), then averaged across the 3 target emotions (Angry, Happy, Sad), averaged over 3 independent generation runs (seeds). Per-emotion and per-recognizer accuracies are reported before averaging.
- **Method's row and numbers (Table 1, ESD):**
  - `GradTTS + DUET`: Angry **75.0%**, Happy **73.8%**, Sad **77.8%**, Avg **75.5%**.
  - Secondary backbone `F5-TTS + DUET`: Angry **40.9%**, Happy **75.2%**, Sad **78.7%**, Avg **64.9%** (Table 2 ablation: w/o guidance 45.4%, w/o steering 40.6%).
- **Baseline rows and numbers (Table 1, ESD):**
  - `Qwen3-TTS (2026)`: Angry **27.7%**, Happy **71.5%**, Sad **41.3%**, Avg **46.8%**.
  - `CosyVoice2 (2024)`: Angry **21.3%**, Happy **43.2%**, Sad **59.3%**, Avg **41.3%**.
  - `EmoKnob (2024)`: Angry **25.2%**, Happy **81.3%**, Sad **16.7%**, Avg **41.1%**.
  - `Unsteered frozen GradTTS`: **Not reported in the paper.**
- **Datasets named in the paper:** ESD (primary target of hackathon card), CREMA-D, IEMOCAP. This study focuses primarily on **ESD English** (the exact target of the hackathon claim card) with full per-emotion, per-recognizer, and per-seed breakdowns.
- **Seeds and spread in the paper:** 3 independent runs averaged; no standard deviation or confidence interval reported.
- **Settings stated in the paper:**
  - Frozen TTS backbones: GradTTS (Popov et al. 2021, `huawei-noah/Grad-TTS`), F5-TTS (Chen et al. 2025, `SWivid/F5-TTS`), plus Matcha-TTS, ProDiff, StableTTS.
  - Guidance & pseudo-labeling SER model: `emotion2vec` (Ma et al. 2024), disjoint from evaluation SER models.
  - Evaluation SER models: HuBERT-large (`facebook/hubert-large-ll60k`) and WavLM-large (`microsoft/wavlm-large`), independently fine-tuned on ESD.
  - Probing: generation-time probing for text-only backbones (GradTTS); reference-speech probing for reference-conditioned backbones (F5-TTS).
  - Steering direction: Eq. (3) `d_e = delta_hat_e + beta * sum_{i=1}^k v_i` with SVD of orthogonalized probe weights `W (I - delta_hat_e delta_hat_e^T)`; norm-adaptive update Eq. (4) `h* = h + lambda * (d_e / ||d_e||) * ||h||`.
  - Mel-space guidance: Eq. (5)–(6) cosine time schedule `w(t)` centered at `t_peak` with half-width `t_width`, gradient of `emotion2vec` cross-entropy loss backpropagated through differentiable vocoder (`g_voc`), norm-bounded trust region `||x0' - x0|| <= gamma * ||x0||`.
- **Settings NOT stated in the paper (no appendix in arXiv:2606.00066v2):**
  - Exact GradTTS checkpoint (LJSpeech single-speaker `grad-tts.pt` vs LibriTTS multi-speaker), number of reverse diffusion steps `T`, and `stoc` / temperature.
  - Exact GradTTS intervention layer `l*`, number of generation-time probing utterances, probe regularization.
  - Exact values of `k`, `beta`, `lambda`, `eta`, `t_peak`, `t_width`, `gamma`, `delta`.
  - Exact ESD test-set subset (standard ESD English has 10 speakers `0011`–`0020`, 300 train / 20 val / 30 test utterances per speaker per emotion; text-only GradTTS synthesizes unique test transcripts).
  - Exact SER fine-tuning hyperparameters (4-class vs 5-class classification head: Neutral/Angry/Happy/Sad vs +Surprise; learning rate; epochs; whether ESD test utterances are evaluated on 30 unique test texts or 300 speaker-utterance pairs).
  - Exact Qwen3-TTS model variant (`1.7B-CustomVoice` vs `1.7B-VoiceDesign` vs `0.6B`) and emotion prompt wording.
  - Speech intelligibility (WER) and unsteered GradTTS SER accuracy.
- **Released code and artifacts found:**
  - No official DUET training/inference code released as of 2026-12-10 (`CodeZx6` GitHub checked).
  - Authors' public listening-test repository `https://github.com/CodeZx6/emotion-eval` contains 36 ESD audio clips (`ours`, `qwen3tts`, `cosyvoice2`, `emoknob`, 3 clips per emotion), `selection_metadata.json` (`{"backbone": "GradTTS", "dataset": "ESD", "config": "rfas (latent steering)"}`), and `select.html` listing ESD test texts and `GradTTS dual-space (alpha=80)`.
  - Authors' public demo repository `https://github.com/CodeZx6/duet-demo-fresh` contains Ameca robot demo videos.

## 2. Exact Experimental Design

### Stage A — Independent Held-Out SER Evaluators (ESD English)
- Dataset: `AbstractTTS/ESD_english` (10 English speakers `0011`–`0020`, 350 utterances × 5 emotions = 17,500 clips).
- Standard official ESD split (Zhou et al. 2022, Speech Communication):
  - Utterance IDs `0001`–`0020` (20/spk): Validation (or check exact ESD official split: official ESD assigns `0001-0020` evaluation/val, `0021-0050` test, `0051-0350` train — we will verify the exact official ESD utterance index convention against the texts in `CodeZx6/emotion-eval/select.html`!).
- Fine-tune TWO independent SER models strictly on ESD Train, checkpoint-selected by ESD Val accuracy (never test):
  1. `facebook/hubert-large-ll60k` + classification head (5-class ESD emotions: Neutral, Angry, Happy, Sad, Surprise; we ALSO log 4-class excluding Surprise as a sensitivity check, since Surprise is unused).
  2. `microsoft/wavlm-large` + classification head (same exact split & protocol).
- Verification gate on evaluators: Both fine-tuned SER models must achieve >90% test accuracy on real ESD ground-truth test audio (matching standard ESD SER ceiling ~85–95% shown in DUET Figure 2a: Happy ~90%, Sad ~87%, Angry ~83%).

### Stage B — Author-Released Audio Audit (Zero-Ambiguity Anchor)
- Download the authors' own 36 ESD listening-test audio clips from `CodeZx6/emotion-eval/audio/{ours,qwen3tts,cosyvoice2,emoknob}` and score all 36 clips with:
  - Our two held-out ESD SER evaluators (HuBERT-large, WavLM-large),
  - `emotion2vec_plus_large` (the guidance recognizer),
  - `openai/whisper-small` ASR (intelligibility / transcript fidelity).
- Reported beside the main reproduction (not a substitute for full ESD test evaluation, since N=9 per system and cherry-picked for listening test).

### Stage C — Core Reproduction: Frozen GradTTS + DUET vs Baselines on ESD Test Set
- **Backbone:** Official `huawei-noah/Grad-TTS` (`grad-tts.pt`, LJSpeech 22.05 kHz, + differentiable `hifigan.pt`), completely frozen.
- **Generation-time Probing (Section 3.1.1):** Generate utterances from frozen GradTTS using ESD train transcripts, label synthesized waveforms using `emotion2vec_plus_large`, record per-layer U-Net hidden states across all layers (`downs.0`, `downs.1`, `downs.2`, `mid_block1`, `mid_attn`, `mid_block2`, `ups.0`, `ups.1`, `final_block`), train linear probes per layer, select `l*` with highest validation probe accuracy, and compute `d_e` via Eq. (2)–(3). Log the pseudo-label class distribution (crucial check: does neutral LJSpeech GradTTS even produce angry/happy/sad pseudo-labels?!).
- **Hyperparameter Calibration (Strictly on ESD Validation Sentences):**
  - Sweep `lambda` (steering strength), `eta` (mel-space guidance strength), `(k, beta)`, and `(t_peak, t_width, gamma)` on ESD validation sentences.
  - Select the best validation operating point by held-out SER accuracy subject to intelligible speech (we report BOTH unconstrained best-SER operating point AND intelligible WER-constrained operating point so there is zero ambiguity!).
- **Main ESD Test Evaluation (3 independent seeds per arm, full ESD English test transcripts):**
  1. `ESD Ground Truth` (upper bound / evaluator ceiling check)
  2. `Trivial Input-Blind Baseline` (constant majority/neutral prediction = 33.3% / 0% per class, for `results_gate.py`)
  3. `GradTTS Unsteered` ($\lambda = 0, \eta = 0$, frozen baseline)
  4. `GradTTS + Random-Direction Steering` (matched norm $\lambda$, random unit vector, control arm)
  5. `GradTTS + DUET Hidden Steering Only` ($\lambda > 0, \eta = 0$)
  6. `GradTTS + DUET Mel Guidance Only` ($\lambda = 0, \eta > 0$)
  7. `GradTTS + DUET Full (Dual-Space)` ($\lambda > 0, \eta > 0$)
  8. `Qwen3-TTS` (`Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` with explicit emotion instructions for Angry/Happy/Sad — strongest supervised baseline in Table 1, paper reports 46.8%)
- **Secondary Cross-Backbone Test (Zero-Shot Voice Cloning — F5-TTS, Table 1 & 2, Figures 1–2):**
  - Run frozen `SWivid/F5-TTS` (reference-speech probing on ESD train, steering + Vocos-backprop `emotion2vec` guidance) on ESD test sentences across Unsteered, Steering-Only, Guidance-Only, and Full DUET arms. Directly checks Figure 1–2's representation claims (linear probe accuracy peaking at middle layer ~16, emotion-speaker subspace orthogonality $|\cos\theta| \approx 0.029$) AND Table 2's ablation!

### Stage D — Mechanistic / Goodhart Diagnostics (Reported Beside Headline)
- On every generated utterance of every arm, measure:
  - **HuBERT-large SER accuracy** (per emotion & Avg)
  - **WavLM-large SER accuracy** (per emotion & Avg)
  - **`emotion2vec_plus_large` SER accuracy** (guidance model — checks guidance overfitting vs cross-evaluator transfer!)
  - **Whisper WER (%)** against ESD ground-truth text (checks whether steering/guidance destroys speech intelligibility!)
  - **Mel/Acoustic distortion & UTMOS** (checks whether mel-space vocoder gradients act as adversarial noise!)

## 3. Pre-Registered Verdict Rules (Committed Before Any Runs)

- **Primary Endpoint:** `Delta_vs_Qwen = Acc_SER(GradTTS + DUET) - Acc_SER(Qwen3-TTS)` and `Delta_vs_Unsteered = Acc_SER(GradTTS + DUET) - Acc_SER(GradTTS Unsteered)`, where `Acc_SER` is macro-averaged across HuBERT-large and WavLM-large and across {Angry, Happy, Sad} on the ESD test set over 3 seeds.
- **VERIFIED (Supported):** On ESD test sentences across 3 seeds, `GradTTS + DUET` achieves `Delta_vs_Qwen >= +10.0 pp` AND `Delta_vs_Unsteered >= +10.0 pp` on the independent dual-SER average, with intelligible speech (mean WER not catastrophically degraded relative to unsteered GradTTS).
- **FALSIFIED (Contradicted):** Under matched ESD evaluation with validation-selected hyperparameters (even across a wide sweep of `lambda` and `eta`), EITHER:
  1. `GradTTS + DUET` fails to exceed `Qwen3-TTS` by at least 10.0 pp (`Delta_vs_Qwen < +10.0 pp`, or reverses), OR
  2. `GradTTS + DUET` fails to exceed unsteered GradTTS by at least 10.0 pp (`Delta_vs_Unsteered < +10.0 pp`), OR
  3. Any apparent SER gain occurs ONLY under catastrophic intelligibility collapse (e.g., WER > 50% / unintelligible adversarial audio) or fails to transfer from the guidance recognizer (`emotion2vec`) to the held-out SER evaluators (HuBERT-large / WavLM-large). *(Note: if the unconstrained SER accuracy passes >= +10 pp only via unintelligible adversarial noise while intelligible operating points fail, we will report BOTH numbers explicitly and explain the Goodhart/adversarial mechanism!)*
- **INCONCLUSIVE:** Hardware/software/checkpoint blockers prevent completing matched evaluation, or seed variance exceeds the decision boundary.
