# Python boundary

Import the functions from the corresponding prism.<module>.api. All analyzers receive only x. Use contracts.py for runtime checks and types.

| Module | Signature | Result |
|---|---|---|
| content | `transcribe(x)` | dict with text str |
| voice | `speaker(x)` | dict with vector float32 ndarray (192,), finite, L2 norm within 1e-4 of 1 |
| voice | `style(x)` | dict with f0_hz float or None, rms_dbfs and duration_s floats, pitch_track list of Hz floats or None every 10 ms, emotion neutral/happy/sad/angry or None |
| voice | `modify(x, *, semitones=0.0)` | waveform, same length |
| acoustics | `estimate(x)` | dict with room dry/short/medium/long, scene quiet/traffic/forest, snr_db and rt60_s floats. Each may be None |
| acoustics | `render(x, *, room="dry", noise="none", snr_db=15.0, seed=42)` | waveform including wet tail |

x and returned audio are contiguous mono float32 NumPy arrays of shape (N,) at 16,000 Hz, finite in [-1, 1]. Never mutate inputs. Use validate_audio(x, source=True) for 1–10 s sources at or above −55 dBFS RMS. Analysis accepts nonempty processed clips through 20 s. Arrays carry no rate metadata, so pass sample_rate at ingestion.

Room presets are dry, bedroom, hall and cathedral. Noise is none, traffic or forest. SNR is 5–30 dB, seed is an integer and pitch is −3 to +3 semitones. Limits are inclusive. Start each variant from the original. Zero pitch and dry/no noise must bypass exactly. Render room before noise. Change one control per scored comparison and keep seed fixed. Never pass presets to estimate.

Invalid inputs raise ValueError. Pending functions raise NotImplementedError. Raise contracts.MissingWeights (a RuntimeError) for missing assets so the pipeline can warn and omit that result. Unexpected errors propagate. A disconnected stage may be bypassed only for an identity operation. Keep unknown estimates and unvoiced pitch null. Use finite native Python floats for numeric measurements. Keep vectors in session memory only. Serialize exports with allow_nan=False.

Illustrative structure for an untrained estimator

```python
{"room": None, "scene": None, "snr_db": None, "rt60_s": None}
```

Use Session.replace before accepting a new source. Capture run_id before doing work and use publish to discard stale variants. Compare measurements separately from requested settings. Without a human reference, report ASR disagreement and leave WER null.
