# Member 3 handoff • acoustics

**Status: code complete for render() and the training pipeline. The room classifier is NOT trained
and no real inference has been run.** The Day 3 sign-off is open.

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

- With acoustics requirements: 74 passed (whole repository).
- With requirements-dev.txt only, as in CI: 72 passed, 2 skipped (classifier tests need sklearn).
- Ruff check, format check and preflight passed. Windows was not tested.

Classifier tests train on synthetic noise bursts. They check mechanics, not accuracy.

## Open items

| Item | Needs |
|---|---|
| Train and validate the classifier, report macro-F1 against majority | LibriSpeech dev-clean (OpenSLR was unreachable from the build machine) |
| Traffic and forest rendering on real audio | Eight different team recordings without speech |
| Measured RIR check | One OpenSLR 28 impulse response |
| Real input ID, output summary, end-to-end runtime | A consented clip and a trained model |
| Model, manifest and noise SHA-256 | Written by train (model.json, manifest.csv) and fetch (assets.json) under .cache/acoustics |
| Day 5 held-out scoring | Frozen model, plus M1 transcription and M2 speaker and pitch |

Runtime so far: rendering a 10 s tone took under 0.02 s on one Linux CPU core.

## Choices where the spec was silent

- "Normalize the complete RIR" means unit L2 norm. Late gain is the late L2 norm relative to the direct impulse.
- Looped noise uses a 50 ms equal-gain crossfade. The seed picks the segment.
- Noise condition and SNR (uniform 5 to 30 dB) are shared by the four rooms of each take.
- The estimator returns null room for silent audio. Scene, SNR and RT60 are always null (no scene head).
- render() raises ValueError if the wet tail would pass the 20 s analysis limit.

## Proposed shared changes (M1, Day 4)

- Add scikit-learn==1.9.1 and joblib==1.6.0 to the root requirements.txt, so CI runs the skipped tests.
- A hosted build needs the trained model and render noise copied into .cache/acoustics. Neither is in git.
