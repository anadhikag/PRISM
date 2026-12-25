# Member 3 handoff • acoustics

**Status: the room classifier is trained and validated on VCTK speech from MS-SNSD, a substitute
for LibriSpeech dev-clean, which was unreachable. It is not the Day 5 evaluation.**

## Trained model

| Item | Value |
|---|---|
| Speech | MS-SNSD clean_train, first 40 speakers by ID: 24 train, 8 validation, 8 test (unused), up to 60 clips of 3-8 s each |
| Noise | MS-SNSD non-speech noise, different files per split, on two takes in three |
| Training windows / validation clips | 21,476 / 1,920 |
| Validation macro-F1 | 0.855 overall, 0.973 clean, 0.794 noisy (majority baseline 0.100) |
| Extra check, 18 other speakers and unused noise files | 0.957 overall, 0.965 clean, 0.953 noisy (previous features: 0.794, 0.867, 0.756) |
| Main confusion | hall (medium) predicted as cathedral (long) |
| Features | Version 2 adds per-band decay and modulation. Forest uses min_samples_leaf=5 |
| Model SHA-256 | f179bdd7297b1e9448d8c474b05d2dcfdcc8a3347f41c60837eb5b009b49b1ab |

Reproduce after checking out MS-SNSD at the commit pinned in prepare_snsd.py:

```sh
python -m prism.acoustics.prepare_snsd MS-SNSD snsd_data
python -m prism.acoustics.train --data snsd_data/speech --background snsd_data/background --clips-per-speaker 60
```

The extra check used up to 20 clips per speaker. The features were chosen on the validation speakers.
All rooms are simulated, with fixed early reflections the model may rely on. No measured impulse response or team recording has been tested.

## Install and run

```sh
python -m pip install -r prism/acoustics/requirements.txt
python -m prism.acoustics.fetch --librispeech          # about 340 MB, SHA-256 checked
python -m prism.acoustics.fetch --noise-dir DIR        # DIR/{render,train,val,test}/{traffic,forest}.wav
python -m prism.acoustics.train                        # add --real-rir PATH for the OpenSLR 28 probe
python -m prism.acoustics.fetch                        # verify inference assets
python -m prism.acoustics.smoke CONSENTED_CLIP.wav
python -m pytest -q tests/acoustics tests/e2e_audio
```

Without recordings, `train --no-noise` works and records `noise_in_training: false` in model.json.
Noise rendering stays unavailable until recordings are imported.

## Pins

Python 3.11, root requirements.txt, scikit-learn 1.9.1, joblib 1.6.0.

## Test counts (Linux, Python 3.11.15)

See the latest CI run. Classifier unit tests train on synthetic bursts and check mechanics only.
Windows was not tested.

## Open items

| Item | Needs |
|---|---|
| Retrain on LibriSpeech dev-clean as planned | Access to OpenSLR |
| Traffic and forest rendering | Team recordings for render, train, val and test |
| Measured RIR check | One OpenSLR 28 impulse response |
| Smoke run on a consented team clip | The team (a public VCTK validation clip was used so far) |
| Day 5 held-out scoring | Frozen model, plus M1 and M2 modules |

## Choices where the spec was silent

- "Normalize the complete RIR" means unit L2 norm. Late gain is the late L2 norm relative to the direct impulse.
- Looped noise uses a 50 ms equal-gain crossfade. The seed picks the segment.
- Noise condition and SNR (uniform 5 to 30 dB) are shared by the four rooms of each take.
- The estimator returns null room for silent audio. Scene, SNR and RT60 are always null (no scene head).
- render() raises ValueError if the wet tail would pass the 20 s analysis limit.

## Proposed shared changes (M1, Day 4)

- Add scikit-learn==1.9.1 and joblib==1.6.0 to the root requirements.txt, so CI runs the skipped tests.
- A hosted build needs the trained model and render noise copied into .cache/acoustics. Neither is in git.
