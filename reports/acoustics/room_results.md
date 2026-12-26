# Room classification results (validation speakers only)

## Data
- Speech: [LibriSpeech dev-clean](https://www.openslr.org/resources/12/dev-clean.tar.gz) (CC BY 4.0), SHA-256 76f87d09...728ab3, up to five 3-8 s clips per speaker.
- Noise: [ESC-50](https://github.com/karolpiczak/ESC-50) (CC BY-NC 3.0). Traffic = engine + car horn. Forest = chirping birds + crickets. Stand-ins, not team recordings.
- Rooms: simulated RIRs from page 6, T = 0.35, 0.9, 2.4 s, varied by 15%.

## Model
Random forest, 150 trees, balanced, min_samples_leaf 5, seed 42. SHA-256 732f32f4aa0e71ca0988f3f0d662658ec7cdafe921cf0e65a721099f1ece2148.

## Features (2 s windows, 1 s hop)
Decay slope statistics, spectral flux, MFCC 1-13 means and SDs, and decay slopes, level range and envelope modulation in four frequency bands. No duration, filename or preset is used.

## Split (by speaker, before augmentation)
- Train (24): 84, 174, 251, 422, 652, 777, 1272, 1462, 1673, 1919, 1988, 1993, 2035, 2078, 2086, 2277, 2412, 2428, 2803, 2902, 3000, 3081, 3170, 3536
- Validation (8): 3576, 3752, 3853, 5338, 5536, 5694, 5895, 6241
- Test (8, never rendered or scored): 6295, 6313, 6319, 6345, 7850, 7976, 8297, 8842

RIR seeds start at 1,000,000 / 2,000,000 / 3,000,000. Each split has noise from different original recordings. Every clip is cropped to source length. Quiet, traffic and forest each cover one third of takes, and all four rooms of a take share the noise and SNR. Training SNR is random from 5 to 30 dB.

## Results (160 validation clips, four balanced classes, chance 25%)
| Condition | Accuracy | Macro-F1 |
|---|---|---|
| quiet | 0.944 | 0.944 |
| traffic@5dB | 0.500 | 0.490 |
| traffic@10dB | 0.650 | 0.638 |
| traffic@15dB | 0.838 | 0.838 |
| traffic@20dB | 0.919 | 0.919 |
| traffic@30dB | 0.956 | 0.956 |
| forest@5dB | 0.694 | 0.701 |
| forest@10dB | 0.812 | 0.813 |
| forest@15dB | 0.869 | 0.868 |
| forest@20dB | 0.919 | 0.919 |
| forest@30dB | 0.944 | 0.944 |

## Confusion matrices

### quiet
| actual \ predicted | dry | short | medium | long |
|---|---|---|---|---|
| dry | 40 | 0 | 0 | 0 |
| short | 0 | 40 | 0 | 0 |
| medium | 0 | 5 | 35 | 0 |
| long | 0 | 2 | 2 | 36 |

### traffic@5dB
| actual \ predicted | dry | short | medium | long |
|---|---|---|---|---|
| dry | 16 | 0 | 1 | 23 |
| short | 0 | 9 | 7 | 24 |
| medium | 0 | 0 | 17 | 23 |
| long | 0 | 0 | 2 | 38 |

### traffic@10dB
| actual \ predicted | dry | short | medium | long |
|---|---|---|---|---|
| dry | 31 | 1 | 0 | 8 |
| short | 0 | 13 | 16 | 11 |
| medium | 0 | 0 | 20 | 20 |
| long | 0 | 0 | 0 | 40 |

### traffic@15dB
| actual \ predicted | dry | short | medium | long |
|---|---|---|---|---|
| dry | 38 | 0 | 0 | 2 |
| short | 0 | 31 | 5 | 4 |
| medium | 0 | 0 | 25 | 15 |
| long | 0 | 0 | 0 | 40 |

### traffic@20dB
| actual \ predicted | dry | short | medium | long |
|---|---|---|---|---|
| dry | 40 | 0 | 0 | 0 |
| short | 0 | 33 | 5 | 2 |
| medium | 0 | 0 | 35 | 5 |
| long | 0 | 0 | 1 | 39 |

### traffic@30dB
| actual \ predicted | dry | short | medium | long |
|---|---|---|---|---|
| dry | 40 | 0 | 0 | 0 |
| short | 0 | 39 | 1 | 0 |
| medium | 0 | 4 | 36 | 0 |
| long | 0 | 0 | 2 | 38 |

### forest@5dB
| actual \ predicted | dry | short | medium | long |
|---|---|---|---|---|
| dry | 32 | 0 | 0 | 8 |
| short | 0 | 22 | 4 | 14 |
| medium | 1 | 1 | 20 | 18 |
| long | 0 | 0 | 3 | 37 |

### forest@10dB
| actual \ predicted | dry | short | medium | long |
|---|---|---|---|---|
| dry | 38 | 0 | 0 | 2 |
| short | 0 | 26 | 9 | 5 |
| medium | 0 | 1 | 29 | 10 |
| long | 0 | 0 | 3 | 37 |

### forest@15dB
| actual \ predicted | dry | short | medium | long |
|---|---|---|---|---|
| dry | 40 | 0 | 0 | 0 |
| short | 1 | 29 | 8 | 2 |
| medium | 0 | 3 | 34 | 3 |
| long | 0 | 1 | 3 | 36 |

### forest@20dB
| actual \ predicted | dry | short | medium | long |
|---|---|---|---|---|
| dry | 40 | 0 | 0 | 0 |
| short | 0 | 35 | 5 | 0 |
| medium | 0 | 3 | 35 | 2 |
| long | 0 | 1 | 2 | 37 |

### forest@30dB
| actual \ predicted | dry | short | medium | long |
|---|---|---|---|---|
| dry | 40 | 0 | 0 | 0 |
| short | 1 | 39 | 0 | 0 |
| medium | 0 | 3 | 37 | 0 |
| long | 0 | 1 | 4 | 35 |

## Read with care
- Features were chosen using these validation speakers, so the scores are somewhat optimistic. The test speakers remain untouched.
- Rooms are simulated with fixed early reflections. No real room has been tested.
- With 30 clips per speaker, macro-F1 on a 860-clip validation set was 0.889 against 0.861 for this model. Page 6 specifies five.
- Earlier scores used other speech or noise, so do not compare them directly.
