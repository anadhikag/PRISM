# Acoustics architecture

```
render:    source -> simulated RIR (full convolution) -> noise at target SNR -> common peak limit
estimate:  samples -> 2 s windows, 1 s hop -> features -> random forest -> mean probability
```

`rir.py` and `mix.py` generate. `features.py` and `model.py` estimate and import neither of them,
and no preset, seed, duration or filename reaches the classifier. `train.py` is the only place both
sides meet: it labels rendered clips with the class mapped from the room used to make them.

| Room preset | Nominal decay | Classifier label |
|---|---|---|
| dry | none | dry |
| bedroom | 0.35 s | short |
| hall | 0.9 s | medium |
| cathedral | 2.4 s | long |

Features ignore overall gain: decay slope statistics, spectral flux, MFCC 1-13 means and SDs, plus decay slopes,
level range and envelope modulation in four frequency bands.

## Splits and reproduction

LibriSpeech dev-clean speakers, sorted numerically: 24 train, 8 validation, 8 test, up to five
3-8 s clips each. RIR seeds start at 1,000,000, 2,000,000 and 3,000,000. Each split has its own
noise recordings. Test clips are listed in manifest.csv but not rendered or scored by train.py.
Commands are in [the handoff](../../reports/acoustics/handoff.md).

## Limits

Rooms are simulated. Accuracy on them says little about real rooms. Rendering cannot remove
reverberation already in a recording. The model is a local joblib file: load only one you trained.
