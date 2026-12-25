# Room classification results (validation speakers only)

## Data
- Speech: [MS-SNSD](https://github.com/microsoft/MS-SNSD) clean_train (VCTK voices, CC BY 4.0). **Not LibriSpeech dev-clean**, which the build machine could not download.
- Noise: [ESC-50](https://github.com/karolpiczak/ESC-50) (CC BY-NC 3.0). Traffic = engine + car horn. Forest = chirping birds + crickets. Stand-ins, not team recordings.
- Rooms: simulated RIRs from page 6, T = 0.35, 0.9, 2.4 s, varied by 15%.

## Model
Random forest, 150 trees, balanced, min_samples_leaf 5, seed 42. SHA-256 ef7a92896e78d11c87af3b0820680181a141d112c276c9f8d2983427a016dc68.

## Features (2 s windows, 1 s hop)
Decay slope statistics, spectral flux, MFCC 1-13 means and SDs, and decay slopes, level range and envelope modulation in four frequency bands. No duration, filename or preset is used.

## Split (by speaker, before augmentation)
- Train (24): p234, p237, p241, p245, p246, p247, p248, p249, p251, p255, p260, p263, p264, p265, p266, p271, p272, p275, p281, p283, p284, p285, p292, p293
- Validation (8): p295, p298, p299, p301, p302, p303, p304, p305
- Test (8, never rendered or scored): p306, p307, p308, p310, p312, p313, p314, p316

RIR seeds start at 1,000,000 / 2,000,000 / 3,000,000. Each split has noise from different original recordings. Every clip is cropped to source length. Quiet, traffic and forest each cover one third of takes, and all four rooms of a take share the noise and SNR. Training SNR is random from 5 to 30 dB.

## Results (1920 validation clips, four balanced classes, chance 25%)
| Condition | Accuracy | Macro-F1 |
|---|---|---|
| quiet | 0.967 | 0.967 |
| traffic@5dB | 0.579 | 0.573 |
| traffic@10dB | 0.711 | 0.702 |
| traffic@15dB | 0.824 | 0.821 |
| traffic@20dB | 0.913 | 0.912 |
| traffic@30dB | 0.966 | 0.966 |
| forest@5dB | 0.689 | 0.684 |
| forest@10dB | 0.808 | 0.804 |
| forest@15dB | 0.889 | 0.888 |
| forest@20dB | 0.932 | 0.932 |
| forest@30dB | 0.957 | 0.957 |

## Confusion matrices

### quiet
| actual \ predicted | dry | short | medium | long |
|---|---|---|---|---|
| dry | 480 | 0 | 0 | 0 |
| short | 0 | 478 | 2 | 0 |
| medium | 0 | 48 | 432 | 0 |
| long | 0 | 2 | 12 | 466 |

### traffic@5dB
| actual \ predicted | dry | short | medium | long |
|---|---|---|---|---|
| dry | 337 | 4 | 5 | 134 |
| short | 0 | 136 | 85 | 259 |
| medium | 0 | 5 | 181 | 294 |
| long | 0 | 0 | 23 | 457 |

### traffic@10dB
| actual \ predicted | dry | short | medium | long |
|---|---|---|---|---|
| dry | 461 | 2 | 0 | 17 |
| short | 1 | 205 | 102 | 172 |
| medium | 0 | 11 | 230 | 239 |
| long | 0 | 0 | 10 | 470 |

### traffic@15dB
| actual \ predicted | dry | short | medium | long |
|---|---|---|---|---|
| dry | 478 | 1 | 0 | 1 |
| short | 1 | 316 | 113 | 50 |
| medium | 0 | 15 | 312 | 153 |
| long | 0 | 0 | 4 | 476 |

### traffic@20dB
| actual \ predicted | dry | short | medium | long |
|---|---|---|---|---|
| dry | 480 | 0 | 0 | 0 |
| short | 0 | 399 | 73 | 8 |
| medium | 0 | 22 | 399 | 59 |
| long | 0 | 1 | 4 | 475 |

### traffic@30dB
| actual \ predicted | dry | short | medium | long |
|---|---|---|---|---|
| dry | 480 | 0 | 0 | 0 |
| short | 0 | 461 | 19 | 0 |
| medium | 0 | 33 | 445 | 2 |
| long | 0 | 2 | 9 | 469 |

### forest@5dB
| actual \ predicted | dry | short | medium | long |
|---|---|---|---|---|
| dry | 412 | 3 | 2 | 63 |
| short | 18 | 232 | 98 | 132 |
| medium | 8 | 23 | 225 | 224 |
| long | 8 | 6 | 12 | 454 |

### forest@10dB
| actual \ predicted | dry | short | medium | long |
|---|---|---|---|---|
| dry | 473 | 1 | 0 | 6 |
| short | 7 | 319 | 88 | 66 |
| medium | 2 | 36 | 298 | 144 |
| long | 5 | 6 | 8 | 461 |

### forest@15dB
| actual \ predicted | dry | short | medium | long |
|---|---|---|---|---|
| dry | 480 | 0 | 0 | 0 |
| short | 3 | 390 | 71 | 16 |
| medium | 1 | 44 | 376 | 59 |
| long | 1 | 4 | 14 | 461 |

### forest@20dB
| actual \ predicted | dry | short | medium | long |
|---|---|---|---|---|
| dry | 480 | 0 | 0 | 0 |
| short | 1 | 436 | 43 | 0 |
| medium | 0 | 47 | 413 | 20 |
| long | 0 | 4 | 16 | 460 |

### forest@30dB
| actual \ predicted | dry | short | medium | long |
|---|---|---|---|---|
| dry | 480 | 0 | 0 | 0 |
| short | 0 | 465 | 15 | 0 |
| medium | 0 | 48 | 431 | 1 |
| long | 0 | 2 | 17 | 461 |

## Read with care
- Features were chosen using these validation speakers, so the scores are somewhat optimistic. The test speakers remain untouched.
- Rooms are simulated with fixed early reflections. No real room has been tested.
- Earlier scores (about 60 and 79 with noise) used different noise and mixed random SNRs, so do not compare them directly.
