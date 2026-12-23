# Member 3 • Room rendering and blind estimation

Read the root AGENTS.md and docs/OWNERSHIP.md first. The following Round 2 work starts after Phase 0.

Outcome Synthesize repeatable room and noise edits, then predict the room from audio alone.
Keep the generator and estimator separate so a correct prediction means something.
Write access prism/acoustics/**, tests/acoustics/**, reports/acoustics/**. From Day 4 add
tests/e2e_audio/**, reports/eval_audio/**, THIRD_PARTY.md and docs/architecture/**. Own the
audio asset manifest and redistribution notes.

## Day 1  /  Implement render()

In rir.py use dry = [1]. For bedroom, hall and cathedral choose nominal decay times T = 0.35, 0.9 and
2.4 s. Set L = ceil(16000 T). Add early taps at 12 and 29 ms with gains 0.28 and 0.17 to a unit impulse.
Start seeded Gaussian late reflections at 30 ms, with amplitude envelope 10^(−3t/T), t in seconds.
Scale late L2 norm to 0.45 and normalize the complete RIR. Label these simulated rooms.
In mix.py compute full scipy.signal.fftconvolve. Add a deterministic segment from a team-recorded,
speech-free traffic or forest track. For short tracks loop with crossfades. Scale noise using
RMS(wet)/(RMS(noise) × 10^(SNR/20)) over the first N samples of both. Reject silent noise. Apply one
common gain if the mix peaks above 1. Return float32. Bypass dry/none exactly.

## Day 2  /  Train estimate()

Use LibriSpeech dev-clean. Sort numeric speaker IDs and assign the first 24 to training, next 8 to
validation and remaining 8 to testing. Select up to five 3–8 s clips per actor by sorted ID. Save source,
speaker, split, RIR seed, T, noise ID and SNR in manifest.csv. Keep seeds and noise recordings disjoint
across splits.
Render all four classes per take. Vary T by ±15% and late gain from 0.3 to 0.6. Balance noise conditions
across rooms. Crop each to source length for training. At inference use fixed 2 s windows with 1 s hop,
pad shorter audio, average probabilities. Avoid duration, filenames and preset metadata as features.
In train.py fit a 150-tree balanced RandomForestClassifier, seed 42, on window log-energy decay
slopes, spectral flux and MFCC 1–13 means and SDs. Use dry/short/medium/long labels. Train a
separate scene head only with independent recordings per split. Otherwise return null for scene, SNR
and RT60 unless specifically trained.

## Day 3  /  Verify before integration

Signal Assert exact bypass, N + L − 1 wet length, finite peaks ≤1, deterministic seeds,
differing wet tails and achieved SNR within 0.25 dB before limiting.
Estimator Reject split overlap. Reload the model and compare validation macro-F1 against
majority prediction. Shuffle file names and verify predictions stay fixed. Include
one held-out real RIR from OpenSLR 28 if available.
