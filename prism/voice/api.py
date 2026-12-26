"""Member 2 • Offline voice operations."""

import json
from threading import Lock

import numpy as np

import config as c
import contracts as ct

from . import fetch, prosody

_ecapa = None
_style_model = None
_ecapa_lock = Lock()
_style_lock = Lock()


def _build_ecapa(path):
    """Use the pinned recipe's embedding path only. No Hub or YAML loader."""
    import torch
    from speechbrain.inference.classifiers import EncoderClassifier
    from speechbrain.lobes.features import Fbank
    from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
    from speechbrain.processing.features import InputNormalization

    network = ECAPA_TDNN(
        input_size=80,
        channels=[1024, 1024, 1024, 1024, 3072],
        kernel_sizes=[5, 3, 3, 3, 1],
        dilations=[1, 2, 3, 4, 1],
        attention_channels=128,
        lin_neurons=c.VECTOR_SIZE,
    )
    network.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    modules = {
        "compute_features": Fbank(n_mels=80),
        "mean_var_norm": InputNormalization(norm_type="sentence", std_norm=False),
        "embedding_model": network,
    }
    return EncoderClassifier(modules=modules, hparams={}, run_opts={"device": "cpu"}).eval()


def _load_ecapa():
    global _ecapa
    with _ecapa_lock:
        if _ecapa is None:
            path = c.model_cache("voice") / fetch.MODEL / fetch.WEIGHT
            fetch.verify(path)
            _ecapa = _build_ecapa(path)
        return _ecapa


def speaker(x: ct.Waveform) -> ct.Speaker:
    """Extract a unit speaker embedding."""
    ct.validate_audio(x)
    model = _load_ecapa()
    import torch

    with torch.inference_mode():
        emb = model.encode_batch(torch.from_numpy(x.copy()).unsqueeze(0))
    vector = emb.flatten().cpu().numpy().astype(np.float32)
    norm = float(np.linalg.norm(vector.astype(np.float64)))
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Invalid ECAPA embedding norm")
    vector /= norm
    ct.validate_vector(vector)
    return {"vector": vector}


def _load_style_model():
    global _style_model
    with _style_lock:
        if _style_model is not None:
            return _style_model
        folder = c.model_cache("voice") / "style"
        checkpoint = folder / "style_encoder_lambda0.1.pt"
        preprocessor_file = folder / "preprocessor.npz"
        labels_file = folder / "label_order.json"
        if not all(p.is_file() for p in (checkpoint, preprocessor_file, labels_file)):
            return None

        import torch

        from . import train

        labels = json.loads(labels_file.read_text(encoding="utf-8"))
        if labels != train.EMOTION_LABELS:
            raise ValueError("Unexpected emotion label order")
        preprocessor = train.FeaturePreprocessor.load(preprocessor_file)
        model = train._build_style_encoder("cpu")
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        _style_model = (model.eval(), preprocessor, labels)
        return _style_model


def _emotion(x64, f0):
    bundle = _load_style_model()
    if bundle is None:
        return None
    import torch

    from . import train

    model, preprocessor, labels = bundle
    features = train.extract_style_features(x64, f0=f0)
    with torch.inference_mode():
        _, logits = model(torch.from_numpy(preprocessor.transform(features)).unsqueeze(0))
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite style logits")
        return labels[logits.argmax(dim=1).item()]


def style(x: ct.Waveform) -> ct.Style:
    """Measure prosody independently of optional emotion weights."""
    ct.validate_audio(x)
    x64 = x.astype(np.float64)
    f0, _ = prosody.pitch(x64)
    voiced = f0[f0 > 0]
    rms = float(np.sqrt(np.mean(x64**2)))
    return {
        "f0_hz": float(np.median(voiced)) if voiced.size else None,
        "rms_dbfs": float(20 * np.log10(max(rms, 1e-8))),
        "duration_s": len(x) / c.SAMPLE_RATE,
        "pitch_track": [float(v) if v > 0 else None for v in f0],
        "emotion": _emotion(x64, f0),
    }


def modify(x: ct.Waveform, *, semitones: float = 0.0) -> ct.Waveform:
    """Shift voiced pitch in semitones."""
    ct.validate_audio(x)
    ct.validate_pitch(semitones)
    if semitones == 0.0:
        return x.copy()
    y = prosody.modify_pitch(x.astype(np.float64), semitones)
    y /= max(1.0, float(np.max(np.abs(y))))
    result = np.ascontiguousarray(y, dtype=np.float32)
    ct.validate_audio(result)
    return result
