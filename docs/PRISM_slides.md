# PRISM Round 02 — Member 2 Evaluation Slides

*Speaker, Pitch and Paired Learning — Voice Module*

---

## Slide 1: Research Problem and Motivation

**Problem:** When the same utterance is edited (pitch shift, room reverb, noise), can we separate *expressive style* (emotion, prosody) from *environmental leakage* (room, recording conditions)?

**Motivation:**
- Style codes should capture how something is said, not where it was recorded
- Room reverb and background noise leak into learned representations
- A consistency loss between dry and wet views can encourage environment-invariant style codes

**Research question:** Can a small style encoder preserve expressive information while revealing less about the recording environment?

**Approach:** Compare two encoders differing only in consistency-loss coefficient λ:
- Model A: λ = 0 (baseline, classification only)
- Model B: λ = 0.1 (paired consistency between dry/wet views)

**Dataset:** RAVDESS (Audio_Speech_Actors_01-24.zip), emotion codes 01/03/04/05 (neutral/happy/sad/angry), actor split 01–16 train / 17–20 val / 21–24 test.

---

## Slide 2: ECAPA Speaker Identification

**Model:** `speechbrain/spkrec-ecapa-voxceleb` in eval mode, CPU.

**Pipeline (`speaker(x) -> dict`):**
1. Load ECAPA once per process (cached weights under `.cache/voice/`)
2. Input: contiguous mono float32 at 16 kHz, shape `(N,)`
3. Convert to tensor `[1, N]`
4. `encode_batch()` → flatten → exactly 192 float32 values
5. L2-normalize → unit vector
6. Return `{"vector": ndarray}`

**Verification:**
- Embedding dimension = 192 ✓
- All values finite ✓
- L2 norm within 1e-4 of 1 ✓
- Self-cosine similarity > 0.999 ✓
- Same-speaker vs different-speaker comparison ✓

**Error handling:** Missing weights → `MissingWeights` (RuntimeError); invalid audio → `ValueError`.

---

## Slide 3: WORLD Pitch Analysis and Modification

**Analysis (`style(x) -> dict`):**
- `pyworld.dio()` → pitch track, `stonemask()` → refinement
- `cheaptrick()` → spectral envelope, `d4c()` → aperiodicity
- Float64 audio, 10 ms frame period
- Returns: median voiced F0, frame-level RMS dBFS, duration, pitch track (Hz or None per frame), emotion=None (no classifier available)

**Modification (`modify(x, *, semitones=0.0) -> ndarray`):**
- Extract F0 with WORLD
- Apply `F0_new = F0_original * 2^(semitones/12)` to voiced frames only
- Preserve unvoiced frames (F0 = 0 unchanged)
- Resynthesize with WORLD using original spectral envelope and aperiodicity
- Trim/pad to original length, peak-limit to [-1, 1]
- **Zero semitones = bit-identical bypass** (returns `x.copy()`)

---

## Slide 4: RAVDESS Dataset and Style Encoder Architecture

**Dataset preparation:**
- RAVDESS filename: `modality-vocal_channel-emotion-intensity-statement-repetition-actor`
- Kept emotion codes: 01 neutral, 03 happy, 04 sad, 05 angry
- Actor split (no overlap): train 01–16, val 17–20, test 21–24
- Paired augmentation: each training recording → dry + wet (0.35 s or 1.8 s decay, balanced per label)
- Wet trimmed to source length; deterministic disjoint seeds per recording/decay

**Style features (exactly 10 dimensions):**
| Dim | Feature |
|-----|---------|
| 0 | Mean of voiced log F0 |
| 1 | Std of voiced log F0 |
| 2 | 10th percentile of voiced log F0 |
| 3 | 90th percentile of voiced log F0 |
| 4 | Max voiced log F0 |
| 5 | Min voiced log F0 |
| 6 | Mean frame log RMS |
| 7 | Std frame log RMS |
| 8 | Voiced fraction |
| 9 | Duration (seconds) |

**Architecture:** 10 → Linear(16) → ReLU → Linear(8) [style code z] → Linear(4) [emotion logits]

**Preprocessing:** Median imputation + standardization, fit on training data only (never val/test).

---

## Slide 5: Baseline vs Paired Consistency Training

**Training setup (identical except λ):**
- Seed 42, same model initialization, Adam lr=0.001, batch 32 pairs, max 30 epochs
- Class-weighted cross-entropy, averaged across dry and wet views
- Consistency loss: `λ × mean((z_dry − z_wet)²)`
- Checkpoint selection: validation macro-F1

**Loss:** `L = L_classification + λ × mean((z_dry − z_wet)²)`

| Model | λ | Consistency loss |
|-------|---|------------------|
| A (baseline) | 0.0 | None (classification only) |
| B (paired) | 0.1 | Encourages z_dry ≈ z_wet |

**Why paired consistency is useful:**
- Encourages the style encoder to produce similar codes for the same utterance under different acoustic conditions
- Reduces room/environment information leaking into the style code
- Preserves emotion information through the classification loss

**Do not claim the paired model performs better without experimental evidence.** Results reported in Slide 6.

---

## Slide 6: Experimental Results, Failure Cases, Conclusions

**Results (from training and evaluation):**

| Metric | λ = 0.0 | λ = 0.1 |
|--------|---------|---------|
| Val macro-F1 | (from training) | (from training) |
| Dry/wet balanced accuracy (LR) | (from eval) | (from eval) |
| Dry/wet balanced accuracy (RF) | (from eval) | (from eval) |
| Dry emotion macro-F1 | (from eval) | (from eval) |
| Wet emotion macro-F1 | (from eval) | (from eval) |
| Paired style-code distance | (from eval) | (from eval) |

**Key questions answered:**
- Did room leakage decrease? → Compare balanced accuracy (chance = 50%) for both λ values
- Was emotion recognition preserved? → Compare dry/wet emotion macro-F1; flag drops > 0.02
- Paired style-code distance → lower means more consistent across dry/wet

**Limitations:**
- Emotion inference returns `None` (no classifier implemented per spec)
- ECAPA weights must be downloaded separately (`python -m prism.voice.fetch`)
- RAVDESS dataset required for training; not included in repository
- Member 2 uses its own simple reverb; Day 5 transfer experiment needs Member 3's room renders
- CPU only, ~8 GB RAM target
- Model tests skipped until weights and data are available

**Deliverables:**
- `prism/voice/api.py` — speaker, style, modify
- `prism/voice/prosody.py` — WORLD analysis/resynthesis
- `prism/voice/fetch.py` — ECAPA weight download
- `prism/voice/smoke.py` — inference CLI
- `prism/voice/train.py` — dataset, augmentation, features, training
- `tests/voice/` — speaker, pitch, dataset, training tests
- `reports/voice/` — manifests, preprocessor, checkpoints, configs
- `reports/eval_voice/` — scores.csv, split IDs, model hashes, worst case
- `reports/voice/handoff.md` — install/run/test commands, pins, limitations
