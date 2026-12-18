# Classical DSP Front-End vs. End-to-End Fine-Tuning for Noise-Robust Indian-English ASR (`whisper-tiny.en`)

**Repository:** `BennyPerumalla/zave-asr-dsp-ft`  
**Author:** Benny Balaraju Perumalla  
**Date:** December 2026  

---

## Abstract

We conduct a controlled 2×2 ablation study evaluating whether a classical digital signal processing (DSP) speech front-end improves automatic speech recognition (ASR) robustness when paired with `openai/whisper-tiny.en` on Indian-accented English (`ai4bharat/Svarah`) under additive environmental noise (`ashraq/esc50`). Across four acoustic conditions (`clean`, `10 dB`, `5 dB`, and `0 dB` SNR; 666 utterances per split), classical DSP degrades zero-shot pretrained Whisper in every regime (+3.44 to +10.87 pp WER). However, end-to-end fine-tuning neutralizes this domain-mismatch penalty: fine-tuned DSP converges within ±1.11 pp of fine-tuned raw across all SNRs, slightly outperforming raw fine-tuning on **Clean** (11.56% vs. 11.65% WER) and **0 dB** (42.89% vs. 43.18% WER), while cutting hallucinated insertions at 0 dB by 53 errors (763 → 710). Overall, domain- and noise-matched fine-tuning—not front-end filtering—is the dominant lever, yielding ~27 pp absolute WER reduction at 0 dB SNR.

---

## 1. Motivation & Experimental Design

Pretrained Whisper models are trained on massive weakly supervised, largely unprocessed audio corpora. Inserting a classical DSP front-end (filtering, noise suppression, dynamic range processing) at inference time alters spectral envelopes and noise-floor statistics, introducing acoustic mismatch for frozen weights.

To isolate the independent and combined effects of **front-end DSP** and **fine-tuning**, we evaluate four experimental arms under identical dataset splits and evaluation normalization:

| Arm | Model Weights | Input Front-End | Purpose |
| :--- | :--- | :--- | :--- |
| **Arm 1** | Zero-shot (`openai/whisper-tiny.en`) | Raw waveform | Pretrained baseline |
| **Arm 2** | Zero-shot (`openai/whisper-tiny.en`) | Classical DSP | Measures zero-shot DSP mismatch penalty |
| **Arm 3** | Fine-tuned (800 steps) | Raw waveform | Measures pure fine-tuning robustness gain |
| **Arm 4** | Fine-tuned (800 steps) | Classical DSP | Tests whether training adapts Whisper to DSP artifacts |

### Training & Evaluation Configuration
* **Speech Corpus:** `ai4bharat/Svarah` (Indian-accented English; 666 utterances per evaluation split)
* **Noise Augmentation:** `ashraq/esc50` mixed at controlled SNRs (`clean`, `noisy_10db`, `noisy_5db`, `noisy_0db`)
* **Hardware:** Kaggle `GPU T4 x2` (total run duration: 2877.5 s across baseline evaluation and both training arms)
* **Optimization:** 800 steps per fine-tuning arm (~4.79 epochs), `batch_size = 16`, validation evaluated every 100 steps
* **Text Normalization:** `processor.tokenizer.normalize` (patched for `transformers` API compatibility; commit `1e931ef`)

---

## 2. Quantitative Results

### 2.1 Final 2×2 Test Matrix (WER / CER %)

Values are reported as **WER / CER (%)** across 666 utterances per split; lower is better.

| Acoustic Split | Arm 1: Zero-Shot Raw | Arm 2: Zero-Shot DSP | Arm 3: Fine-Tuned Raw | Arm 4: Fine-Tuned DSP | Δ Zero-Shot (Arm 2 − Arm 1) | Δ Fine-Tuned (Arm 4 − Arm 3) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Clean** | 15.99 / 7.75 | 19.76 / 10.05 | 11.65 / 5.61 | **11.56 / 5.54** | +3.77 pp | **−0.09 pp** |
| **Noisy 10 dB** | 31.49 / 18.18 | 34.93 / 19.68 | **19.10 / 10.57** | 19.73 / 11.31 | +3.44 pp | +0.63 pp |
| **Noisy 5 dB** | 43.92 / 26.97 | 54.79 / 33.58 | **26.43 / 15.59** | 27.54 / 16.39 | +10.87 pp | +1.11 pp |
| **Noisy 0 dB** | 70.21 / 43.87 | 73.78 / 50.49 | 43.18 / 27.43 | **42.89 / 27.83** | +3.57 pp | **−0.29 pp** |

![WER across SNR for all four experimental arms](results/figures/wer_across_snr.png)

### 2.2 Error-Type Decomposition (Substitutions / Insertions / Deletions)

Raw error counts across all 666 utterances per split reveal *how* DSP and fine-tuning alter failure modes:

| Split | Arm | Substitutions (Rate) | Insertions (Rate) | Deletions (Rate) | Total Errors |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Clean** | Arm 1 (ZS Raw) | 686 (10.36%) | 257 (3.88%) | 116 (1.75%) | 1,059 |
| | Arm 2 (ZS DSP) | 753 (11.37%) | 436 (6.58%) | 120 (1.81%) | 1,309 |
| | Arm 3 (FT Raw) | 510 (7.70%) | 143 (2.16%) | 119 (1.80%) | 772 |
| | Arm 4 (FT DSP) | 503 (7.59%) | 150 (2.26%) | 113 (1.71%) | **766** |
| **10 dB** | Arm 1 (ZS Raw) | 1,304 (19.69%) | 606 (9.15%) | 176 (2.66%) | 2,086 |
| | Arm 2 (ZS DSP) | 1,499 (22.63%) | 621 (9.38%) | 194 (2.93%) | 2,314 |
| | Arm 3 (FT Raw) | 869 (13.12%) | 232 (3.50%) | 164 (2.48%) | **1,265** |
| | Arm 4 (FT DSP) | 926 (13.98%) | 234 (3.53%) | 147 (2.22%) | 1,307 |
| **5 dB** | Arm 1 (ZS Raw) | 1,779 (26.86%) | 868 (13.10%) | 262 (3.96%) | 2,909 |
| | Arm 2 (ZS DSP) | 2,035 (30.72%) | 1,303 (19.67%) | 291 (4.39%) | 3,629 |
| | Arm 3 (FT Raw) | 1,190 (17.96%) | 389 (5.87%) | 172 (2.60%) | **1,751** |
| | Arm 4 (FT DSP) | 1,267 (19.13%) | 364 (5.50%) | 193 (2.91%) | 1,824 |
| **0 dB** | Arm 1 (ZS Raw) | 2,468 (37.26%) | 1,797 (27.13%) | 386 (5.83%) | 4,651 |
| | Arm 2 (ZS DSP) | 2,560 (38.65%) | 1,761 (26.59%) | 566 (8.54%) | 4,887 |
| | Arm 3 (FT Raw) | 1,853 (27.97%) | 763 (11.52%) | 244 (3.68%) | 2,860 |
| | Arm 4 (FT DSP) | 1,872 (28.26%) | **710 (10.72%)** | 259 (3.91%) | **2,841** |

![Error type decomposition at 0 dB SNR](results/figures/error_breakdown_0db.png)

### 2.3 Validation Convergence

| Step | Epoch | Arm 3 (`RAW`) Loss | Arm 3 WER / CER (%) | Arm 4 (`DSP`) Loss | Arm 4 WER / CER (%) | Δ WER (DSP − Raw) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **100** | 0.60 | 0.5926 | 14.88 / 6.82 | 0.6054 | 16.64 / 9.43 | +1.76 pp |
| **200** | 1.20 | 0.5485 | 14.23 / 6.51 | 0.5608 | 14.53 / 6.71 | +0.30 pp |
| **300** | 1.80 | 0.5323 | 13.89 / 6.52 | 0.5451 | 14.17 / 6.64 | +0.28 pp |
| **400** | 2.40 | 0.5284 | 13.68 / 6.31 | 0.5408 | 13.95 / 6.67 | +0.27 pp |
| **500** | 2.99 | 0.5191 | 13.91 / 6.42 | 0.5313 | 13.82 / 6.58 | **−0.09 pp** |
| **600** | 3.59 | 0.5182 | 13.47 / 6.34 | 0.5308 | 13.59 / 6.47 | +0.12 pp |
| **700** | 4.19 | **0.5174** | **13.21 / 6.17** | **0.5303** | **13.40 / 6.36** | +0.19 pp |
| **800** | 4.79 | 0.5173 | 13.27 / 6.19 | 0.5304 | 13.43 / 6.39 | +0.16 pp |

![Validation WER and Loss convergence curves](results/figures/val_convergence.png)

---

## 3. Analysis & Key Findings

1. **Fine-tuning is the primary driver of robustness.** Relative to Zero-Shot Raw (Arm 1), fine-tuning reduces WER by **27.03 pp** (Arm 3) and **27.32 pp** (Arm 4) at 0 dB SNR, and by **17.49 pp** (Arm 3) and **16.38 pp** (Arm 4) at 5 dB SNR.
2. **Domain adaptation closes the zero-shot DSP gap.** Frozen `whisper-tiny.en` suffered severe mismatch under DSP (+10.87 pp WER at 5 dB, driven by insertions surging from 868 to 1,303). During fine-tuning, the initial +1.76 pp validation gap at step 100 shrank to +0.30 pp by step 200 and stabilized near parity by step 500–800.
3. **Classic DSP shifts the error tradeoff under extreme noise.** At 0 dB SNR, Fine-Tuned DSP suppresses hallucinated **insertions** (`763 → 710`, −53 errors) at the cost of slight increases in **substitutions** (+19) and **deletions** (+15)—consistent with aggressive spectral attenuation removing low-energy noise bursts along with weak consonant cues.
4. **Mid-SNR trade-off favors Raw fine-tuning.** At 10 dB and 5 dB, where residual noise is less likely to trigger hallucinations, DSP processing introduces mild distortion that elevates substitutions (`869 → 926` at 10 dB; `1,190 → 1,267` at 5 dB), giving Arm 3 a modest +0.63 to +1.11 pp advantage.

---

## 4. Limitations & Future Work

* **Single model scale:** Results apply to `openai/whisper-tiny.en` (39M parameters); larger Whisper backbones may exhibit different sensitivity to front-end spectral distortion.
* **Fixed augmentation pool:** Noise augmentation used `ashraq/esc50` clips; evaluating out-of-distribution non-stationary noise (e.g., babble, traffic, reverberant rooms) would further test generalization.
* **Adaptive front-end gating:** Because Raw excels at mid-SNRs while DSP reduces insertions at 0 dB, an SNR-conditioned bypass or soft neural mask trained jointly with the encoder is a natural next step.

---

## 5. Reproducibility

```bash
# 1. Regenerate figures from saved metrics JSONs
python scripts/plot_results.py

# 2. Key artifacts
results/baseline_metrics.json
results/raw/test_metrics.json
results/raw/training_history.json
results/dsp/test_metrics.json
results/dsp/training_history.json
results/figures/wer_across_snr.png
results/figures/val_convergence.png
results/figures/error_breakdown_0db.png
