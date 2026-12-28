# Voice Recovery A

The separate PRISM-voice worktree on `fix/voice-integration` starts directly at
`origin/member2` commit `e9e44c217b6162dc2f4655053172939c68524246`, unchanged
since audit. Sandhya’s history remains intact. No merges, commits or pushes.
The original feature/content workspace stays at fef5b63.

## Scope

- Relocated voice/{api,prosody,train}.py over placeholders in prism/voice.
  Reused the measured F0 in style features. Zero and fully unvoiced edits
  return copies. Voiced edits use a single peak gain after length matching.
- Implemented prism/voice/{fetch,smoke}.py and pinned requirements.txt there.
  PRISM_M2_Training.ipynb now calls the verified fetch in the process that
  sets its cache. No notebook execution or changes to experimental results.
- Updated tests/voice/test_{pitch,speaker,training}.py and added test_fetch.py.
  The slow training test now passes separate synthetic train and validation
  lists to the existing signature. No training was run.
- Shared foundation, UI, content, acoustics, root requirements and CI unchanged.
  No UI flow changed. This is module verification only.

## WORLD on consented speech

The smoke reader averages channels and resamples to 16 kHz before validation.
N is identical for the original, +2 and −2. Zero was byte-identical on all five.
Each edited waveform was reanalyzed independently. Measured semitones are
`12 * log2(edited median voiced F0 / original median voiced F0)`.

| WAV | N each | seconds | RMS dBFS | original Hz | +2 Hz | shift | −2 Hz | shift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 01 | 86357 | 5.3973 | −36.68 | 222.01 | 247.49 | +1.880 | 193.60 | −2.371 |
| 02 | 77141 | 4.8213 | −33.90 | 204.94 | 229.55 | +1.963 | 181.61 | −2.092 |
| 03 | 98987 | 6.1867 | −35.40 | 195.76 | 213.96 | +1.539 | 172.38 | −2.202 |
| 04 | 98304 | 6.1440 | −36.31 | 194.69 | 216.65 | +1.851 | 171.73 | −2.172 |
| 05 | 105131 | 6.5707 | −35.67 | 197.50 | 221.65 | +1.997 | 175.44 | −2.051 |

All 10 shifts were within 0.5 semitones. Largest error was 0.461 on 03 upward.
These are five recordings of one person. They establish no speaker discrimination.
No personal audio or embeddings were written to this report or tracked.

## Assets

`python -m prism.voice.fetch` downloaded and verified the only checkpoint used by
encode_batch without classifier or embedding normalization. The local module
construction follows the [pinned SpeechBrain recipe](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/blob/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286/hyperparams.yaml).
The cache file is `.cache/voice/spkrec-ecapa-voxceleb/embedding_model.ckpt`.
SHA-256 `0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2`
is checked before publication and on cold load.

Pending from Sandhya are `style_encoder_lambda0.0.pt`, `style_encoder_lambda0.1.pt`,
`preprocessor.npz` and `label_order.json`. After trusted transfer, run
`python -m prism.voice.fetch --style-dir PATH_TO_MODELS` against the training
output models folder or notebook MODELS_DIR. It installs all four together in
`.cache/voice/style` without network access or overwriting a bundle. Inference
uses lambda 0.1. Missing optional files leave emotion null while prosody remains
available. Verify the real bundle and logits separately before enabling emotion.
No RAVDESS, held-out actor, room leakage or retraining work was performed.

## CPU environment and ECAPA results

Isolated Windows Python 3.11.18 in PRISM-voice/.venv, with 13.38 GiB free
before setup. Installed via pip and uv in stages. Torch and torchaudio
2.8.0+cpu came from the PyTorch CPU index. SpeechBrain 1.0.3, pyworld 0.3.5,
psutil 7.2.2, requests 2.32.5, NumPy 2.4.6, SciPy 1.17.1, SoundFile 0.14.0
and scikit-learn 1.9.1 coexist with the foundation pins. No CUDA build.
For a fresh 3.11 environment use
`python -m pip install -r requirements-dev.txt -r prism/voice/requirements.txt`.
The combined one-step install and Linux were not tested. Day 4 should retain
matched CPU wheels and requests, then retest the combined lock. SpeechBrain
uses deprecated torchaudio backend discovery and AMP APIs. Review before
upgrading torchaudio. No current dependency conflict observed.

`python -m prism.voice.smoke --audio ../prism-recordings/sample_01.wav`
passed with HF_HUB_OFFLINE=1. A separate five-file run invoked the same
module via runpy with a Python audit hook rejecting socket.connect and
socket.getaddrinfo. No connection was needed. Initialization including
imports and hash verification took 4.846 s once. All outputs had shape
(192,), dtype float32, and repeated-inference cosine 1.000000 to six places.
The same CPU eval model instance was reused throughout. Warm time is one
repeat per clip. RSS is the process working set after that repeat, not peak.

| WAV | L2 norm | warm ms | RSS MiB |
|---|---:|---:|---:|
| 01 | 0.99999997 | 706 | 454.5 |
| 02 | 1.00000002 | 517 | 453.8 |
| 03 | 0.99999996 | 640 | 470.9 |
| 04 | 1.00000005 | 652 | 475.7 |
| 05 | 1.00000004 | 753 | 478.2 |

## Verification and decision

| Command | Final outcome |
|---|---|
| python -m pip check | No broken requirements |
| python scripts/preflight.py | Passed |
| python -m pytest -q tests/voice | 49 passed, 8 deselected |
| python -m pytest -q tests/voice -m model | 5 real ECAPA tests passed, 52 deselected, 3 upstream warnings |
| python -m pytest -q tests and python -m pytest -q | Each 92 passed, 8 deselected |
| python -m ruff check . and python -m ruff format --check . | Both passed |
| git diff --check | Passed with Windows line-ending notices |
| git status --short | Only the scoped changes above and this report, all unstaged |

No skips or outstanding test failures. Default selection excluded five model
tests and three slow dataset, augmentation and training tests. Only the model
group was run separately. Cache concurrency, download integrity and gain tests
use doubles. The WAV measurements above use real models and WORLD.
Early checks during installation hit incomplete NumPy and Torch installs,
a fixture error and missing requests on SpeechBrain import. All were resolved.

**Ready for Day 4 module integration with emotion unavailable.** No current
blocker for speaker, prosody or pitch on the tested machine. The style
bundle transfer and validation remain open. Application integration and
matched-actor evaluation remain separate tasks.
