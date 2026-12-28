# Phase 2C pre-evaluation protocol

Approved base b2f05ec. [The machine-readable lock](freeze.json) binds production code, evaluators, local CPU package versions, source archives, model files, test noise digests, checkpoint selection and metric definitions. This document and the lock precede reserved scoring. Never regenerate the lock to resume a run.

## Questions and fixed comparisons

1. Does speech survive increasing simulated reverberation? Use the 40 reserved dev-clean IDs in the original five-take manifest, five eligible takes per speaker, no substitutions. Compare dry with production bedroom, hall and cathedral at the recorded room seeds, without noise or pitch shifts. Retain float playback WAVs privately with tails. All analysis uses only the first N samples. Run base.en once per view with the locked production settings. Normalize official chapter references and transcripts with the application word policy. Sum substitutions, deletions and insertions over total reference words. Pool the repeated views descriptively. Measure cosine to each dry ECAPA output and absolute semitone drift from median voiced WORLD F0 on the same source. Omit undefined pitch and count missing values. Rank maximal WER and drift and minimal cosine by stable take alias.
2. Does the corrected room forest generalize? Evaluate original and candidate on identical inputs, in dry/short/medium/long order. Report four-class macro-F1, accuracy, precision, recall, errors and truth-row confusions. A constant prediction gives .10 F1 and .25 accuracy. Separately repeat the validation protocol using original test-only RIR variation and gains, quiet and each test-only track at 5/10/15/20/30 dB. Use one seed per take (noise-v2/test/source), a common excerpt and first-N calibrated residuals across rooms. The secondary quiet condition differs from production presets. Use only the two forests in this grid.
3. Does paired consistency reduce recoverable recording information while preserving emotion? Score the six archived models at their validation-selected epochs with frozen processors and heads. RAVDESS actors 21–24 were used in Sandhya's historical experiment. They were reserved from corrected development only. Score all 112 eligible takes in neutral/happy/sad/angry order. Use the original Gaussian wet assignment, crop and RMS pairing. Fit the standardizer and logistic probe, and separately the depth-4 balanced 300-tree forest, on both views of actors 01–16 only. Balanced accuracy has chance .50. Report both probes alongside dry and wet macro-F1, per-coordinate paired MSE, mean pair L2, pooled coordinate variance, norm and fraction of dimensions with SD below 1e−5. Flag a paired wet F1 change below −.02. Use paired minus baseline changes and sample SD over the three shared initializations. Lower distance alone cannot establish invariance.
4. For transfer, use identical native training codes, probe algorithms and seeds and the same dry test codes. Replace only the wet test view with Member 3 production bedroom for the .35 s group and cathedral for the 1.8 s group (production decay 2.4 s), same full-identity RIR seed, no pitch or noise. Crop the production result to N without additional RMS matching. Transfer tests a change in renderer and level treatment together.

## Execution

Use the repository root, existing Windows Python 3.11 CPU environment and one OpenMP, MKL and OpenBLAS thread. Keep Whisper's two internal CPU threads. Run one module at a time. Place the pinned inputs at the relative locations in scripts/research/freeze.py, with both existing room installations and verified voice assets. Run these commands in order.

```
python -m pip install --target .cache/phase2c/probe172 --no-deps --only-binary=:all: scikit-learn==1.7.2
python -m pytest -q tests/integration/test_phase2c.py
python -m scripts.research.voice_final development
python -m scripts.research.speech_final development
python -m scripts.research.voice_final final
python -m scripts.research.speech_final final
```

The final commands require the committed lock, matching code and environment, and both local development pass records. Development checks cover six sets of logits, probe and emotion scores, representation diagnostics, production transfer rendering and the first frozen validation take across all 44 grid rows. The numerical tolerance for the voice replay is 1e−5. Resume an interrupted command unchanged. Private checkpoints, features, replay clips and references remain in the ignored .cache/phase2c directory keyed by freeze digest. Only aggregate and public dataset evidence may be published. No threshold or model selection follows scoring.
During development verification the local scikit-learn 1.9.1 forest probe differed by +0.017857 BA on seed 42 baseline despite identical logits. The gate rejected this run. The voice process alone uses the archived 1.7.2 probe version from an isolated directory. Room models retain 1.9.1. No reserved data contributed to this environment correction.

## Input-contract correction after the first extraction attempt

The initial freeze at ff1570a has SHA-256 2602a56ff35b80ac04307a19dec40273a4a61600b4b95f778c4dbdee3f2ba631. The voice run stopped after 27 feature records when resampling overshoot violated the production renderer input contract. No model scores were computed in that attempt. Preserve that private cache separately. The independent speech run uses the original lock.

For the voice rerun only, apply the existing production ingestion rule before Member 3 rendering. If the resampled float32 input peak exceeds 1, divide that input by its peak without modifying the native views. Keep the first N output samples with no RMS rematching. Record affected counts privately. The sole lock change is the voice evaluator source digest. All model, feature, partition, metric and selection settings are unchanged. Check both development gates again and commit this correction before starting fresh voice extraction.
