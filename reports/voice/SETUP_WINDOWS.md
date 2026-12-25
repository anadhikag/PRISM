# Member 2 — Windows PowerShell Setup Guide

Run all commands from the PRISM checkout root:
`C:\Users\Sanja\OneDrive\Desktop\PRISM\PRISM`

## Step 0 — Verify Python 3.11

```powershell
python --version
# Must show: Python 3.11.x
```

## Step 1 — Create and activate virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

## Step 2 — Install base dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

## Step 3 — Install Member 2 voice dependencies

```powershell
python -m pip install -r prism/voice/requirements.txt
```

Pinned versions:

| Package | Version |
|---------|---------|
| torch | 2.3.1 |
| torchaudio | 2.3.1 |
| speechbrain | 1.0.5 |
| pyworld | 0.3.2 |
| scikit-learn | 1.5.2 |
| numpy | 2.4.6 |

## Step 4 — Download ECAPA speaker weights (required before speaker() works)

```powershell
python -m prism.voice.fetch
```

This downloads `speechbrain/spkrec-ecapa-voxceleb` into:

```
.cache/voice/spkrec-ecapa-voxceleb/
```

SHA-256 hashes are recorded in:

```
.cache/voice/hashes.sha256
```

## Step 5 — Run the foundation preflight check

```powershell
python scripts/preflight.py
```

Expected output: `Ready: Python 3.11, foundation pins, paths and imports verified.`

## Step 6 — Run Member 2 tests

Interface tests (no weights needed — these run immediately):

```powershell
python -m pytest -q tests/voice -m "not model and not slow"
```

All tests including model-marked (requires ECAPA weights from Step 4):

```powershell
python -m pytest -q tests/voice -m "model"
```

Full voice suite:

```powershell
python -m pytest -q tests/voice
```

## Step 7 — Run smoke test on a consented local WAV clip

```powershell
python -m prism.voice.smoke <path_to_wav>
```

## Step 8 — Training (requires RAVDESS dataset — do not run until dataset supplied)

```powershell
python -m prism.voice.train --dest reports/voice --zip /path/to/Audio_Speech_Actors_01-24.zip --epochs 30 --batch-size 32 --lr 0.001
```

## Step 9 — Day 5 room-leakage evaluation (requires trained models from Step 8)

```powershell
python reports/eval_voice/evaluate_room_leakage.py ^
  reports/voice/models ^
  reports/voice/dataset_manifest.json ^
  reports/voice/models/preprocessor.npz ^
  reports/eval_voice
```

---

## Expected test counts

- `tests/voice/test_speaker.py`: 6 tests
- `tests/voice/test_pitch.py`: 10 tests
- `tests/voice/test_dataset.py`: 5 tests
- `tests/voice/test_training.py`: 9 tests
- `tests/voice/test_voice.py`: 3 tests (existing)
- **Total: 33 tests**

---

## Cache directory layout (after fetch)

```
.cache/
└── voice/
    ├── spkrec-ecapa-voxceleb/
    │   ├── model.ckpt
    │   └── ...
    └── hashes.sha256
```

**Model downloads are kept out of module imports** — weights load only when `speaker()` is first called, and only after `fetch()` has populated the cache.
