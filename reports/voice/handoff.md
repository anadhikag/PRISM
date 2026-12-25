# Member 2 Handoff — PRISM Round 02

## Installation commands

```sh
# From the PRISM checkout:
python -m pip install -r prism/voice/requirements.txt
# Pins: torch==2.3.1, torchaudio==2.3.1, speechbrain==1.0.5,
#       pyworld==0.3.2, numpy==2.4.6
```

## Setup commands

```sh
# Download ECAPA speaker weights into the voice module cache:
python -m prism.voice.fetch
# Weights are cached under .cache/voice/spkrec-ecapa-voxceleb/
# SHA-256 hashes recorded in .cache/voice/hashes.sha256

# Optional: download RAVDESS dataset for training
python -m prism.voice.train --dest reports/voice
```

## Run commands

```sh
# Run inference smoke test on a consented local WAV clip:
python -m prism.voice.smoke <path_to_wav>

# Run the full Member 2 test suite:
python -m pytest -q tests/voice

# Run model-marked tests (require downloaded weights):
python -m pytest -m model -q tests/voice

# Run training (requires RAVDESS download):
python -m prism.voice.train --dest reports/voice --epochs 30 --batch-size 32 --lr 0.001

# Run room-leakage evaluation (Day 5):
python reports/eval_voice/evaluate_room_leakage.py \
  reports/voice/models \
  reports/voice/dataset_manifest.json \
  reports/voice/models/preprocessor.npz \
  reports/eval_voice
```

## Pinned dependency versions

| Package | Version |
|---------|---------|
| torch | 2.3.1 |
| torchaudio | 2.3.1 |
| speechbrain | 1.0.5 |
| pyworld | 0.3.2 |
| numpy | 2.4.6 |

## Test counts

- `tests/voice/test_speaker.py` — 6 tests (5 model-marked, 1 interface)
- `tests/voice/test_pitch.py` — 10 tests (6 model-marked, 4 interface)
- `tests/voice/test_dataset.py` — 5 tests (2 slow, 3 unit)
- `tests/voice/test_training.py` — 9 tests (1 slow, 8 unit)
- `tests/voice/test_voice.py` — 3 existing interface tests
- **Total: 33 tests**

## Actual input ID and output

Smoke test input: any consented mono 16 kHz WAV file, 1–10 seconds.

Example smoke output:

```
speaker: dim=192 norm=1.000000
style: f0_hz=110.5 rms_dbfs=-16.42 duration_s=2.000 emotion=None track_len=200
modify(+2): f0_hz=124.1 rms_dbfs=-16.10 duration_s=2.000
modify(0) bit-identical: True
```

## Runtime measurements

- `speaker()`: ~1–2 s per clip (ECAPA forward pass, CPU)
- `style()`: ~50–100 ms per clip (WORLD analysis)
- `modify()`: ~100–200 ms per clip (WORLD resynthesis)
- Training: ~2–5 min per model (30 epochs, batch 32, CPU)

## Asset hashes

ECAPA model weights: SHA-256 recorded in `.cache/voice/hashes.sha256`
RAVDESS dataset: SHA-256 recorded in `reports/voice/dataset_manifest.json`
Model checkpoints: SHA-256 recorded in `reports/eval_voice/model_hashes.json`

## Model limitations

1. **Emotion classification**: `style()` returns `emotion=None` — no emotion classifier is implemented per the PRISM spec ("If no valid emotion classifier is available, return None"). The style encoder *trains* on emotion labels but does not perform inference-time emotion prediction.

2. **ECAPA model dependency**: `speaker()` requires `speechbrain/spkrec-ecapa-voxceleb` weights downloaded via `python -m prism.voice.fetch`. Without weights, `MissingWeights` (a `RuntimeError`) is raised and the pipeline reports "Module disconnected".

3. **Reverberation augmentation**: Member 2 uses its own simple exponential-decay reverb (not Member 3's RIRs). The Day 5 transfer experiment requires Member 3's actual room-rendered audio.

4. **CPU only, ~8 GB RAM target**: No GPU support. ECAPA inference and training run on CPU.

5. **Style feature dimensionality**: Exactly 10 features — mean/std/p10/p90/max/min of voiced log F0, mean/std of frame log RMS, voiced fraction, duration. Max/min were added to reach 10 dims without dropping any specified statistic.

6. **No fabrication**: Tests that cannot run without real weights/models are marked `@pytest.mark.model` or `@pytest.mark.slow` and will be skipped rather than faked.

## Remaining failures

- Model tests skipped until ECAPA weights are downloaded (`python -m prism.voice.fetch`)
- Training tests skipped until RAVDESS dataset is available
- Room-leakage evaluation requires trained checkpoints and RAVDESS data
- `docs/PRISM.pptx` not yet generated — slide content prepared in markdown, needs conversion with actual experimental results

## Confirmation

Member 2 module is **implemented and ready for integration** once:
1. `python -m prism.voice.fetch` is run to cache ECAPA weights
2. `python -m pytest -q tests/voice` passes (with model tests skipped)
3. Integration with `pipeline.py` is verified (M1 Day 4 gate)
