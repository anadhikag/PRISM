# Member 3 handoff • acoustics

**Status: the room classifier is trained and validated on VCTK speech from MS-SNSD, a substitute
for LibriSpeech dev-clean, which was unreachable. It is not the Day 5 evaluation.**

## Trained model

Current numbers, split, confusion matrices and model hash are in [room_results.md](room_results.md).
Reproduce after checking out MS-SNSD and ESC-50:

```sh
python -m prism.acoustics.prepare_snsd MS-SNSD snsd_data
python -m prism.acoustics.prepare_noise ESC-50 noise
python -m prism.acoustics.fetch --noise-dir noise
python -m prism.acoustics.train --data snsd_data/speech --clips-per-speaker 60
python -m prism.acoustics.evaluate --data snsd_data/speech
```

## Test counts (Linux, Python 3.11.15)

See the latest CI run. Classifier unit tests train on synthetic bursts and check mechanics only.
Windows was not tested.

## Open items

| Item | Needs |
|---|---|
| Retrain on LibriSpeech dev-clean as planned | Access to OpenSLR |
| Traffic and forest rendering | Works with ESC-50 stand-ins. Replace with team recordings |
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
