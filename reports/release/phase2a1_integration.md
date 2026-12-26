# Phase 2A.1 · Local CPU integration

## Source history

Local branch `integration/phase2` in PRISM-integration. After fetch all three verified local and tracking tips matched. Both ordinary --no-ff merges completed without conflicts.

| Step | Input | Result |
|---|---|---|
| feature/content | fef5b6318c9a78fef4405c071049423c047f5fc0 | base |
| fix/voice-integration | 461e1d15c7104c12cb800ac6da439161edcfeca0 | ea651f3316f0cee64e731538cb9be3949a53478e |
| verify/acoustics | 4fb06fae23d77d0dd952362ce00efdaf7ad24f43 | b1485d2830f462264ee762a85488bb89ce69a099 |

Local main 738f1b6 trails origin/main 44a1db9 by c9262a5 and 44a1db9 (evaluation script addition and deletion, no net tree change). The voice history includes both via 77d2711 and subsequently added the evaluation script at 4aad0fe. Ancestry check passed. No additional main merge required at this snapshot. Fetch and check again before PR. Member 3 tip 11b5d27 is included. Member 2 implementation through e9e44c2 is included. The separate 3a6acc1 adds only a handoff document outside the verified revision. No separate teammate merges, pushes or changes on main.

## Reproduction

Windows x64 CPython 3.11.18, i5-10210U (4 cores, 8 logical), 8 GB. Use a fresh environment. Keep foundation requirements unchanged. [Complete Windows inventory](../../requirements-cpu-win311.txt) pins direct and transitive versions including development tools. No Linux verification.

```powershell
uv venv --python 3.11.18 .venv
.\.venv\Scripts\python.exe -m ensurepip
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu-win311.txt
.\.venv\Scripts\python.exe -m pip check
# Populate the ignored cache before running this command
.\.venv\Scripts\python.exe -m scripts.release.phase2a1 CONSENTED.wav
```

### Local assets

Copy only these regular files into a fresh ignored .cache, retaining relative paths. Use trusted verified caches. Do not load arbitrary joblib or checkpoint files. [SHA-256 manifest](../../scripts/release/assets.sha256) covers both acoustic metadata files, classifier, render tracks, ECAPA and all four original style files. The harness checks the manifest and both ASR directories before loading weights.

* Content uses [fetch.py](../../prism/content/fetch.py) for independent hashes of config.json, tokenizer.json, vocabulary.txt and model.bin under content/REVISION. Systran faster-whisper base.en 3d3d5dee26484f91867d81cb899cfcf72b96be6c (production, CPU INT8, two threads, one worker, beam one) and tiny.en 0d3d19a32d3338f10357c0889762bd8d64bbdeba (installed only).
* Voice uses speechbrain/spkrec-ecapa-voxceleb 0f99f2d0ebe89ac095bcc5903c4dd8f72b367286 and original style bundle. Checked against [Recovery A](../voice/recovery_a.md) and [A.1](../voice/recovery_a1.md). Both lambda values retained, 0.1 provisional.
* Acoustics uses only model/{room_rf.joblib,model.json}, noise/assets.json and noise/render/{traffic,forest}.wav under acoustics. Compared all five with the trusted Joel ZIP. Forest classifier SHA-256 732f32f4aa0e71ca0988f3f0d662658ec7cdafe921cf0e65a721099f1ece2148. No training or evaluation audio needed.

## Dependency resolution

Initial free space 10.61 GiB, about 6.29 GiB after tests. Offline uv seeding lacked wheel and the uv cache lacked faster-whisper. Used ensurepip and installed the two 2.8.0+cpu wheels from the PyTorch CPU index via pip cache. An early PyPI-only attempt could not resolve the local CPU suffix before these finished. Afterward pip resolved requirements-dev and all module pins together using PyPI with the voice index directive omitted for that step. Kept setuptools 80.9.0 from the voice environment. FastAPI 0.168.5, httpcore2 and httpx2 2.18.2, Typer 0.30.1, SpeechBrain 1.0.3, WORLD 0.3.5, CTranslate2 4.6.3, scikit-learn 1.9.1 and joblib 1.6.0 worked together. No source builds. Froze all 92 packages from this environment. Verified the lock with pip install --no-index --dry-run against the installed environment. No second clean reinstall. All requested major imports passed, torch.version.cuda was None and inspected signatures matched docs/API_CONTRACTS.md.

## One-process verification

The harness uses Session.replace, analyse, generate and publish. It instruments the six production defaults, passes only the first N waveform samples to each analyzer and retains full immutable audio. Each source is reanalyzed per run. Both edits start from that source. Zero pitch and identity were byte-exact. Full tails measured 5,599 and 38,399 additional samples. Both noise outputs differed from quiet bedroom and each other. The +2 edit kept N samples before dry rendering. No stage warnings, mutation, stale publish, replacement models or missing predictions. All four cached objects retained identity. HF offline and a Python audit hook rejected DNS and socket attempts during inference, with none observed. This check does not instrument native network traffic.

The consented take had N = 86,357 samples at 16 kHz (5.3973 s). Seed 42 throughout. SNR set to 15 dB, active only with noise. All clips returned nonempty ASR, validated unit float32 ECAPA vectors of length 192, WORLD tracks, experimental angry predictions and blind room classes. Scene, SNR and RT60 remained null. No confirmed reference, so WER stayed null. Disagreement compares normalized ASR to source. Signed shifts use 12 log2 of the F0 ratio. No personal text, waveform or embeddings exported.

| Run / clip | Requested room, noise, pitch | Full samples | Playback s | Disagreement | Cosine | Hz | Shift st | Room estimate | Render ms | Analysis s |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| first / source | original | 86357 | 5.397 | — | 1.000 | 222.015 | 0.000 | dry | — | 3.075 |
| first / A | bedroom, none, 0 | 91956 | 5.747 | 0 | 0.923 | 218.602 | -0.268 | short | 13.56 | 2.334 |
| first / B | cathedral, none, 0 | 124756 | 7.797 | 0 | 0.882 | 222.151 | 0.011 | long | 14.41 | 2.660 |
| warm1 / source | original | 86357 | 5.397 | — | 1.000 | 222.015 | 0.000 | dry | — | 2.417 |
| warm1 / A | bedroom, none, 0 | 91956 | 5.747 | 0 | 0.923 | 218.602 | -0.268 | short | 4.37 | 2.414 |
| warm1 / B | cathedral, none, 0 | 124756 | 7.797 | 0 | 0.882 | 222.151 | 0.011 | long | 10.52 | 2.080 |
| warm2 / source | original | 86357 | 5.397 | — | 1.000 | 222.015 | 0.000 | dry | — | 2.072 |
| warm2 / A | bedroom, none, 0 | 91956 | 5.747 | 0 | 0.923 | 218.602 | -0.268 | short | 4.11 | 2.125 |
| warm2 / B | cathedral, none, 0 | 124756 | 7.797 | 0 | 0.882 | 222.151 | 0.011 | long | 7.91 | 2.059 |
| warm3 / source | original | 86357 | 5.397 | — | 1.000 | 222.015 | 0.000 | dry | — | 2.051 |
| warm3 / A | bedroom, none, 0 | 91956 | 5.747 | 0 | 0.923 | 218.602 | -0.268 | short | 4.29 | 2.276 |
| warm3 / B | cathedral, none, 0 | 124756 | 7.797 | 0 | 0.882 | 222.151 | 0.011 | long | 8.73 | 2.111 |
| identity / source | original | 86357 | 5.397 | — | 1.000 | 222.015 | 0.000 | dry | — | 2.565 |
| identity / A | dry, none, 0 | 86357 | 5.397 | 0 | 1.000 | 222.015 | 0.000 | dry | 0.08 | 2.591 |
| noise / source | original | 86357 | 5.397 | — | 1.000 | 222.015 | 0.000 | dry | — | 2.689 |
| noise / A | bedroom, traffic, 0 | 91956 | 5.747 | 0 | 0.795 | 221.377 | -0.050 | short | 26.99 | 2.596 |
| noise / B | bedroom, forest, 0 | 91956 | 5.747 | 0 | 0.824 | 219.634 | -0.187 | short | 30.18 | 2.691 |
| pitch / source | original | 86357 | 5.397 | — | 1.000 | 222.015 | 0.000 | dry | — | 2.554 |
| pitch / A | dry, none, 0 | 86357 | 5.397 | 0 | 1.000 | 222.015 | 0.000 | dry | 0.07 | 2.266 |
| pitch / B | dry, none, 2 | 86357 | 5.397 | 0 | 0.810 | 247.486 | 1.880 | dry | 0.07 | 2.128 |

### Latency and memory

Fresh interpreter launch through harness import took 11.589 s (parent perf_counter to child after import). Verification and ingestion took 1.507 s. Explicit initialization includes lazy imports, with WORLD imported alongside the style model. Summing these stages and the first comparison gives approximately 38.564 s cold to first comparison. Filesystem caches were not flushed. Timings below are seconds summed across calls per run. Wall includes orchestration and scoring overhead. Identity uses one variant. Each room run includes source plus two independent edits, 12 analyzer calls in total.

| Run | Wall | Modify | Render | Whisper | ECAPA | Style | Estimate |
|---|---:|---:|---:|---:|---:|---:|---:|
| first | 9.069 | 0.000 | 0.028 | 4.822 | 2.912 | 0.212 | 0.121 |
| warm1 | 6.931 | 0.000 | 0.015 | 4.065 | 2.570 | 0.181 | 0.095 |
| warm2 | 6.274 | 0.000 | 0.012 | 3.565 | 2.427 | 0.173 | 0.090 |
| warm3 | 6.457 | 0.000 | 0.013 | 3.775 | 2.418 | 0.163 | 0.083 |
| identity | 5.159 | 0.000 | 0.000 | 2.945 | 2.000 | 0.136 | 0.074 |
| noise | 8.040 | 0.000 | 0.057 | 4.652 | 2.982 | 0.219 | 0.124 |
| pitch | 7.233 | 0.281 | 0.000 | 3.927 | 2.753 | 0.177 | 0.092 |

All three warm runs met the 20 s target. No thread tuning. Keep jobs serialized given limited headroom. Peak sampled RSS 810.3 MiB, minimum available system RAM 924.8 MiB at nominal 100 ms sampling during harness execution. Transient peaks can be missed.

| Stage | Load s | RSS MiB | Available MiB |
|---|---:|---:|---:|
| before | — | 98.9 | 1714 |
| whisper | 10.335 | 352.6 | 1444.8 |
| ecapa | 1.847 | 523.7 | 1266.5 |
| style | 0.050 | 524.3 | 1266.2 |
| forest | 4.167 | 584.3 | 1196 |
| first | — | 640.1 | 1044.9 |
| warm1 | — | 639.7 | 1084.9 |
| warm2 | — | 639.5 | 1088 |
| warm3 | — | 638 | 1088.6 |
| end | — | 654.9 | 1173.5 |

## Automated verification

Run from the root in the activated environment. No test failures remain.

| Command | Outcome |
|---|---|
| python --version, python -m pip check, python scripts/preflight.py | 3.11.18, clean, ready |
| python -m pytest -q -rs tests/content | 92 passed |
| python -m pytest -q -rs tests/voice | 49 passed, 8 deselected |
| python -m pytest -q -rs tests/acoustics | 30 passed, 1 skipped |
| python -m pytest -q -rs tests/contract | 31 passed |
| python -m pytest -q -rs | 211 passed, 1 skipped, 8 deselected |
| python -m pytest -q -rs tests/voice -m model | 5 passed, 52 deselected, 3 warnings |
| python -m ruff check . and python -m ruff format --check . | clean, 100 formatted |
| git diff --check and git status --short | clean whitespace, review changes only |

Default testpaths selects tests. The first combined collection failed because both modules supplied test_dataset.py. Added tests/voice/__init__.py to isolate imports without changing coverage. Background noise planning stores native paths or split/condition. The Windows regression now checks the immediate parent via Path for every non-none entry. The only skip tests automatic seeding from an optional unzipped prism/acoustics/artifacts tree. The actual ignored cache passed inference. Acoustic regression fixtures fit temporary synthetic forests only. Five model and three slow tests are excluded by default. The separate ECAPA tests checked dimension, finiteness, norm, self-cosine and repeated audio. Existing SpeechBrain warnings concern deprecated torchaudio backend enumeration (twice) and AMP custom_fwd.

The actual app.py built Gradio 6.34.0 with sharing disabled, served HTTP 200 with the gradio-app element on loopback and was stopped. No browser workflow or UI edits.

## Scope and follow-up

Voice research still has deterministic exponential augmentation, ineffective seeds, unequal batch ordering, angry predictions on all five prior personal takes and previously evaluated test actors. Treat emotion as experimental. Check RAVDESS rights before public use. Acoustics training uses room-specific noise seeds. Version a per-take noise seed and repeat controlled noisy validation separately. Fix short replacement track crossfades at loop boundaries. Resolve ESC-50 attribution and redistribution before sharing or replace and revalidate. No research records changed.

Phase 2A.2 should wire the full UI, distinguish playback and scoring lengths, test replacement, reset, stale completions, two sessions, missing-model warnings and exports, then remeasure end-to-end latency. Keep WORLD resynthesis controls and held-out work separate. No deployment or release decision here.
