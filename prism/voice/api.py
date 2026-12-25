"""Member 2 • Expose voice operations through api.py."""

from pathlib import Path

import numpy as np

import config as c
import contracts as ct

# Cached model, loaded once per process.
_ecapa = None
# Cached trained style model, loaded only when emotion is requested.
_style_model = None
_style_preprocessor = None
_style_labels = None


def _load_style_model():
    """Load and cache the trained style encoder and preprocessing assets."""
    global _style_model, _style_preprocessor, _style_labels

    if _style_model is not None:
        return _style_model, _style_preprocessor, _style_labels

    import json

    import torch

    from . import train

    model_dir = Path(c.model_cache("voice")) / "style"
    checkpoint = model_dir / "style_encoder_lambda0.1.pt"
    preprocessor_file = model_dir / "preprocessor.npz"
    labels_file = model_dir / "label_order.json"

    required = [checkpoint, preprocessor_file, labels_file]
    missing = [str(p) for p in required if not p.is_file()]

    if missing:
        raise ct.MissingWeights(
            "Missing style model files: " + ", ".join(missing)
        )

    try:
        model = train._build_style_encoder("cpu")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.eval()

        preprocessor = train.FeaturePreprocessor.load(preprocessor_file)
        labels = json.loads(labels_file.read_text())

        if labels != ["neutral", "happy", "sad", "angry"]:
            raise ValueError("Unexpected emotion label order")

    except Exception as exc:
        raise ct.MissingWeights(f"Failed to load style model: {exc}") from exc

    _style_model = model
    _style_preprocessor = preprocessor
    _style_labels = labels

    return _style_model, _style_preprocessor, _style_labels


def _load_ecapa():
    """Load and cache the ECAPA speaker model."""
    global _ecapa
    if _ecapa is not None:
        return _ecapa
    try:
        from importlib import import_module

        import_module("torch")
        import_module("torchaudio")
        from speechbrain.pretrained import SpeakerRecognition
    except ImportError as exc:
        raise ct.MissingWeights("torch, torchaudio and speechbrain are required for speaker embeddings") from exc

    cache_dir = Path(c.model_cache("voice"))
    model_dir = cache_dir / "spkrec-ecapa-voxceleb"
    if not model_dir.exists():
        raise ct.MissingWeights(f"ECAPA weights not found in {cache_dir}; run python -m prism.voice.fetch")

    try:
        model = SpeakerRecognition.from_hparams(
            source=str(model_dir),
            savedir=str(cache_dir),
            run_opts={"device": "cpu"},
        )
    except Exception as exc:
        raise ct.MissingWeights(f"Failed to load ECAPA weights: {exc}") from exc

    model.eval()
    _ecapa = model
    return _ecapa


def speaker(x: ct.Waveform) -> ct.Speaker:
    """Extract a unit speaker embedding."""
    ct.validate_audio(x)

    model = _load_ecapa()

    import torch

    x_tensor = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).unsqueeze(0)
    with torch.no_grad():
        emb = model.encode_batch(x_tensor)

    vector = emb.flatten()
    vector = vector.detach().cpu().numpy().astype(np.float32)

    if vector.shape[0] != 192:
        raise ValueError(f"Expected 192-dimensional embedding, got {vector.shape[0]}")

    if not np.isfinite(vector).all():
        raise ValueError("Embedding contains non-finite values")

    vector = (vector / np.linalg.norm(vector.astype(np.float64))).astype(np.float32)

    if not abs(float(np.linalg.norm(vector.astype(np.float64))) - 1.0) <= c.NORM_TOL:
        raise ValueError("Embedding norm outside tolerance")

    return {"vector": vector}


def style(x: ct.Waveform) -> ct.Style:
    """Measure prosody and optional emotion."""
    ct.validate_audio(x)

    x64 = np.ascontiguousarray(x, dtype=np.float64)

    result = _prosody_style(x64)

    return {
        "f0_hz": result["f0_hz"],
        "rms_dbfs": result["rms_dbfs"],
        "duration_s": result["duration_s"],
        "pitch_track": result["pitch_track"],
        "emotion": result["emotion"],
    }


def _prosody_style(x64: np.ndarray) -> dict:
    import pyworld

    frame_period = 10.0  # ms
    fs = 16000

    f0, t = pyworld.dio(x64, fs=fs, frame_period=frame_period)
    f0 = pyworld.stonemask(x64, f0, t, fs=fs)
    _sp = pyworld.cheaptrick(x64, f0, t, fs=fs)
    _ap = pyworld.d4c(x64, f0, t, fs=fs)

    duration_s = float(len(x64) / fs)

    # Frame-level RMS using hop length from frame period.
    hop_samples = int(round(frame_period / 1000.0 * fs))
    n_frames = max(1, int(round(duration_s * 1000.0 / frame_period)))
    frame_rms = []
    for i in range(n_frames):
        start = i * hop_samples
        end = min(start + hop_samples, len(x64))
        if end > start:
            frame = x64[start:end]
            rms = float(np.sqrt(np.mean(np.square(frame, dtype=np.float64))))
        else:
            rms = 0.0
        frame_rms.append(rms)

    # RMS in dBFS.
    overall_rms = float(np.sqrt(np.mean(np.square(x64, dtype=np.float64))))
    rms_dbfs = float(20.0 * np.log10(max(overall_rms, 1e-8)))

    # Median voiced F0.
    voiced_f0 = f0[f0 > 0]
    if len(voiced_f0) > 0:
        f0_hz = float(np.median(voiced_f0))
    else:
        f0_hz = None

    # Pitch track: list of Hz values or None for unvoiced frames.
    pitch_track: list[float | None] = []
    for val in f0:
        if val > 0:
            pitch_track.append(float(val))
        else:
            pitch_track.append(None)

    # Predict emotion using the trained style encoder.
    import torch

    from . import train

    model, preprocessor, labels = _load_style_model()

    features = train.extract_style_features(
        np.asarray(x64, dtype=np.float32)
    )

    features = np.asarray(features, dtype=np.float32).reshape(1, -1)
    features = preprocessor.transform(features)

    with torch.no_grad():
        feature_tensor = torch.from_numpy(
            np.ascontiguousarray(features, dtype=np.float32)
        )
        _, logits = model(feature_tensor)
        predicted_index = int(torch.argmax(logits, dim=1).item())

    emotion = labels[predicted_index]

    return {
        "f0_hz": f0_hz,
        "rms_dbfs": rms_dbfs,
        "duration_s": duration_s,
        "pitch_track": pitch_track,
        "emotion": emotion,
    }


def modify(x: ct.Waveform, *, semitones: float = 0.0) -> ct.Waveform:
    """Shift voiced pitch in semitones."""
    ct.validate_audio(x)
    ct.validate_pitch(semitones)

    if semitones == 0.0:
        return x.copy()

    x64 = np.ascontiguousarray(x, dtype=np.float64)

    from . import prosody

    y64 = prosody.modify_pitch(x64, semitones)

    # Trim or pad to original length.
    n = x.shape[0]
    if y64.shape[0] > n:
        y64 = y64[:n]
    elif y64.shape[0] < n:
        y64 = np.pad(y64, (0, n - y64.shape[0]), mode="constant")

    y = y64.astype(np.float32)

    # Peak limiting: clip to [-1, 1].
    y = np.clip(y, -1.0, 1.0).astype(np.float32)

    # Ensure contiguous.
    y = np.ascontiguousarray(y, dtype=np.float32)

    return y
