# Voice Recovery B | Controlled validation protocol

## Scope and history

Does paired consistency reduce recoverable dry/wet information while retaining emotion? The original run used a positive exponential regardless of the RNG, reused partial identity keys and advanced the shuffle generator across conditions. Its standalone leakage script resplit examples and refit emotion classifiers. The executed notebook's cell 60 correctly kept probe actors separate. We retain that logic and change the evaluation population to validation. The old CLI also used a single validation decay. Historical code remains at d4771cc. Preserve the original handover, notebook, installed style directory and histories.

Historical test only, baseline then paired, from the original experiment

| Metric | λ 0 | λ 0.1 |
|---|---:|---:|
| Dry macro-F1 | 0.4486 | 0.4274 |
| Wet macro-F1 | 0.4033 | 0.4701 |
| Paired latent MSE | 0.278642 | 0.172491 |
| Logistic balanced accuracy | 0.6786 | 0.6071 |
| Forest balanced accuracy | 0.6429 | 0.6027 |

These values are neither targets nor corrected results. Actors 21–24 were previously evaluated by the team. Their prior exposure limits claims of independent confirmation. No corrected selection, fitting, synthesis or decoding uses these actors. The separate command `python -m scripts.research.voice_final` is disabled until a later review pins the selected export digest. It is excluded from Colab.

## Data and views

RAVDESS speech ZIP SHA-256 `5d208e01632cc3e5242106fa2af3273e6dc5239fb8143131979ac74c4aa40657`. Check 03 audio, 01 speech, emotion, intensity, statement, repetition and actor against the folder. Reject duplicates and incomplete partitions before decoding. Label order is 01 neutral, 03 happy, 04 sad, 05 angry. Counts from 1,464 entries give 28 eligible takes per actor. Split before augmentation. Reserved counts are metadata only.

| Actors | Sources | Neutral | Happy | Sad | Angry |
|---|---:|---:|---:|---:|---:|
| 01–16 train |448|64|128|128|128|
| 17–20 validation |112|16|32|32|32|
| 21–24 reserved |112|16|32|32|32|

Each development class divides exactly in half between 0.35 and 1.8 s. Per decay, training counts are 32/64/64/64 and validation counts 8/16/16/16. Each actor × class × intensity block has two of each decay. A split-specific hash orients a checkerboard over statement and repetition so each marginal is balanced. The exported balance table and manifest preserve assignments. A separate SHA-256 prefix (60 bits) of augmentation version, split and full ID seeds NumPy independently of optimization. Check uniqueness, including across the reserved partition only after freeze.

Member 2 synthesizes ceil(16000 T) taps. Unit direct, 0.28 at 192, 0.17 at 464. From sample 480, Gaussian noise times 10^(-3t/T) with absolute seconds t, scaled to L2 0.45. Normalize total L2 to one. FFT convolve in float64, retain N samples, match wet RMS to dry and divide both by the larger of one and their joint absolute peak. This preserves relative level without clipping, avoids a simple global gain cue and omits tails. Rendering may still change local energy. No PCM16 round trip. These simulations do not establish real-room transfer.

## Features and controls

Use production train.extract_style_features and prosody.pitch. SoundFile reads float64, average channels, convert to float32 and polyphase resample to 16 kHz with reduced integer factors. Float64 WORLD DIO defaults (71–800 Hz, 10 ms step) with StoneMask refinement. Features 1–4 are mean, population SD, p10 and p90 of natural log voiced Hz (F0 > 0). All four are missing for unvoiced clips. Features 5–8 use the same statistics on natural log RMS with floor 1e-8 and nonoverlapping 160-sample frames, rounded frame count, last frame bounded by N. Finish with voiced fraction and duration in seconds. Cache float32, median-impute then compute means and population SD in float64 from both training views only. SD below 1e-8 uses divisor one. Require finite transformed float32 and positive finite scales. Save the fitted preprocessing for all subsequent scoring.

One persistent NPZ per actor and configuration stores the ordered metadata and feature pairs with a checksum. Keys include archive, split, label, room, source code and package versions. Interrupted writes use a temporary file. A changed key rebuilds affected shards. Keep caches private outside Git. All six runs reuse the same features.

Seeds 42, 123, 2026 each compare λ 0 and 0.1. The CPU network is linear 10→16, ReLU, linear 16→8, linear 8→4. Reset initialization and recreate the loader generator per condition. Compare state tensor hashes and SHA-256 of each epoch's ordered int64 indices under fixed batching. Adam 0.001, batch 32 pairs, 30 epochs. Use inverse training class frequencies normalized to mean one. Objective is half the sum of weighted dry and wet CE plus λ times mean squared latent difference. Epoch losses evaluate this objective over each whole split at epoch end. Select the earliest maximum dry validation four-class macro-F1. Wet F1 and last epoch remain diagnostics. Use every seed and reserve 42 for compatibility. Torch deterministic algorithms and one CPU thread reduce variability. Floating point libraries, compiler and CPU differences can still affect ties.

## Readout and interpretation

Reload selected CPU state dictionaries and compare both views against saved validation logits at absolute tolerance 1e-5. Stage the four seed 42 bundle files through the installer in a subprocess with a temporary cache. Never replace active weights. Use the trained head with zero for undefined class scores. Confusion rows are true, columns predicted. Report support, predictions, angry false positives and negatives, actor and intensity breakdowns. Interpret sparse intensity groups alongside their support.

Freeze each model. Each source contributes one dry and one wet code. Fit StandardScaler and logistic regression (2,000 iterations) on training codes only. Separately fit 300 balanced depth-4 trees, both classifiers seeded 42. Evaluate validation balanced accuracy (mean class recall, chance 0.5). Report mean squared coordinate difference separately from mean pair L2 distance, the largest-distance source, mean code norm, pooled per-coordinate population SD and fraction below 1e-5. Read both probes with emotion and variance. Shrinking codes can reduce distance without removing room cues. Report paired minus baseline, mean and sample SD across seeds. Flag wet F1 losses over 0.02, show dry declines and avoid significance claims. Selection on validation makes these exploratory results.

The historical five natural clips all predicted angry. Deliberately exaggerated happy and sad speech reportedly changed predictions. Acted versus spontaneous mismatch is one hypothesis. Review distributions by actor, class and view including duration, F0 and energy. Locally only, pass five consented paths and a frozen FeaturePreprocessor loaded from preprocessor.npz to recovery_data.local_comparison for in-memory training z-scores. Never log, label, tune on or upload these clips. Evaluate feature changes only in a future independent ablation.

## Recovery C execution

1. From the repository root run `python scripts/research/source_bundle.py 1c7da824759c4daad8fe7807b3de25851ce76dfb` to recreate the supplied ignored notebooks/PRISM_voice_source.zip. SHA-256 `6a1f05fecdc2928b0bde62ba8fef8f6879008344bb793b3956e3e5bcecf6eace`.
2. Place the unchanged archive at `/content/drive/MyDrive/PRISM/datasets/Audio_Speech_Actors_01-24.zip`. Upload notebooks/PRISM_Voice_Recovery_B.ipynb to fresh CPU Colab. Check the first cell, Run all, select the source ZIP when prompted, then authorize Drive.
3. The notebook installs a managed CPython 3.11 environment with CPU Torch and builds pyworld 0.3.5 from source with NumPy, Cython and a C++ toolchain. No binary wheel assumption or Windows app lock. Network, compiler availability, package indexes, disk, session limits and Drive sync can interrupt this. Colab execution remains unverified.
4. Inspect all six results. Under `/content/drive/MyDrive/PRISM/experiments/voice_recovery_v2/` retain cache/ and the unique run directory. Restart with Run all to reuse complete actor shards and repeat the small fits in a new directory. A partial directory is incomplete. Download `PRISM_voice_recovery_v2.zip` privately. It contains per-seed checkpoints, labels, preprocessing, validation logits, configuration, histories, metrics and split IDs plus provenance, manifest, balance, distributions, CSV scores and changes, aggregate JSON, plots and checksums. The allowlist excludes audio, embeddings, caches and unrelated files.

## Recovery B verification

Windows CPU development only. Verified archive names and hash, then extracted features for four actor 01 neutral pairs in a temporary directory. No real validation or reserved audio decoded. A synthetic 84-pair, two-epoch experiment exercised all three matched comparisons, reload, installer isolation, probes, plots and ZIP. No official training or corrected scores. No UI path changed.

Pip check and preflight passed. Voice 54 passed, integration 21 passed. Full default pytest 239 passed, one optional acoustic source artifact skipped, nine deselected. All four slow voice tests passed separately with a temporary synthetic filename ZIP for the legacy dataset test (initially skipped without a local ZIP), plus temporary matplotlib 3.10.7. Five model tests outside this research scope remained excluded. Notebook schema and all Python cells validated locally. Ruff and Git checks run before delivery.
