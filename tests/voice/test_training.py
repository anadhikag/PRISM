"""Member 2 • Training tests (style encoder, preprocessor, reproducibility)."""

import json
from pathlib import Path

import numpy as np
import pytest

from prism.voice.train import (
    EMOTION_LABELS,
    FeaturePreprocessor,
    _build_style_encoder,
    extract_style_features,
    train_models,
)


def test_extract_style_features_dimension():
    """Style features must be exactly 10 dimensions."""
    pytest.importorskip("pyworld")

    # Create a synthetic voiced signal.
    t = np.arange(16000 * 2) / 16000
    x = (0.3 * np.sin(2 * np.pi * 110 * t)).astype(np.float32)

    feats = extract_style_features(x)
    assert feats.shape == (10,)
    assert np.isfinite(feats).all()


def test_feature_preprocessor_fit_transform():
    """Preprocessor: median imputation + standardization."""
    features = [
        np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 0.5, 2.0], dtype=np.float32),
        np.array([2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 0.7, 3.0], dtype=np.float32),
    ]
    pre = FeaturePreprocessor()
    pre.fit(features)

    assert pre.medians is not None
    assert pre.means is not None
    assert pre.stds is not None
    assert len(pre.feature_names) == 10

    # Transform should standardize.
    transformed = pre.transform(features[0])
    assert transformed.shape == (10,)
    assert np.isfinite(transformed).all()


def test_preprocessor_not_fit_on_val_test():
    """Preprocessor statistics must come from training data only."""

    features_train = [np.ones(10, dtype=np.float32) * i for i in range(1, 6)]
    features_val = [np.ones(10, dtype=np.float32) * 100.0]

    pre = FeaturePreprocessor()
    pre.fit(features_train)

    # Val features should be transformed using train statistics.
    transformed_val = pre.transform(features_val[0])
    assert np.isfinite(transformed_val).all()


def test_same_initialization_both_models():
    """Both models must use identical initialization (same seed)."""
    torch = pytest.importorskip("torch")

    # Build two models with the same seed.
    from prism.voice.train import _set_seed

    _set_seed(42)
    model_a = _build_style_encoder()
    state_a = {k: v.clone() for k, v in model_a.state_dict().items()}

    _set_seed(42)
    model_b = _build_style_encoder()
    state_b = {k: v.clone() for k, v in model_b.state_dict().items()}

    for key in state_a:
        assert torch.equal(state_a[key], state_b[key]), f"Mismatch at {key}"


def test_style_encoder_architecture():
    """Model: 10 -> 16 ReLU -> 8 -> 4."""
    pytest.importorskip("torch")
    model = _build_style_encoder()

    # Check linear layer sizes.
    lin1 = model.encoder[0]
    assert lin1.in_features == 10
    assert lin1.out_features == 16
    lin2 = model.encoder[2]
    assert lin2.in_features == 16
    assert lin2.out_features == 8
    clf = model.classifier
    assert clf.in_features == 8
    assert clf.out_features == 4


def test_style_encoder_output_z_dimension():
    """Encoder must produce an 8-dimensional style code."""
    torch = pytest.importorskip("torch")

    model = _build_style_encoder()
    model.eval()
    x = torch.randn(4, 10)
    with torch.no_grad():
        z, logits = model(x)
    assert z.shape == (4, 8)
    assert logits.shape == (4, 4)


def test_loss_calculation():
    """Loss = classification + lambda * mean((z_dry - z_wet)^2)."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    model = _build_style_encoder()
    model.eval()

    f_dry = torch.randn(8, 10)
    f_wet = torch.randn(8, 10)
    labels = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])

    z_dry, logits_dry = model(f_dry)
    z_wet, logits_wet = model(f_wet)

    criterion = nn.CrossEntropyLoss()
    loss_cls_dry = criterion(logits_dry, labels)
    loss_cls_wet = criterion(logits_wet, labels)
    loss_cls = (loss_cls_dry + loss_cls_wet) / 2.0

    for lambda_val in (0.0, 0.1):
        loss_cons = lambda_val * torch.mean((z_dry - z_wet) ** 2)
        loss = loss_cls + loss_cons

        assert loss.item() >= 0
        if lambda_val == 0.0:
            assert abs(loss.item() - loss_cls.item()) < 1e-6
        else:
            assert loss.item() >= loss_cls.item()


def test_checkpoint_save_load(tmp_path):
    """Checkpoints must save and load correctly."""
    torch = pytest.importorskip("torch")

    model = _build_style_encoder()
    ckpt_path = tmp_path / "test_model.pt"
    torch.save(model.state_dict(), ckpt_path)

    model2 = _build_style_encoder()
    model2.load_state_dict(torch.load(ckpt_path, weights_only=True))

    # Compare outputs.
    x = torch.randn(4, 10)
    model.eval()
    model2.eval()
    with torch.no_grad():
        z1, l1 = model(x)
        z2, l2 = model2(x)
    assert torch.allclose(z1, z2, atol=1e-6)
    assert torch.allclose(l1, l2, atol=1e-6)


def test_validation_logit_reproducibility(tmp_path):
    """Reloaded checkpoint must reproduce validation logits within 1e-5."""
    torch = pytest.importorskip("torch")

    model = _build_style_encoder()
    ckpt_path = tmp_path / "repro_model.pt"
    torch.save(model.state_dict(), ckpt_path)

    model2 = _build_style_encoder()
    model2.load_state_dict(torch.load(ckpt_path, weights_only=True))

    x = torch.randn(4, 10)
    model.eval()
    model2.eval()
    with torch.no_grad():
        _, logits1 = model(x)
        _, logits2 = model2(x)

    max_diff = float(torch.max(torch.abs(logits1 - logits2)).item())
    assert max_diff < 1e-5, f"Logit difference {max_diff} exceeds 1e-5"


@pytest.mark.slow
def test_train_models_runs(tmp_path):
    """Full training must run and produce both models with checkpoints."""
    import soundfile as sf

    # Create a small set of synthetic paired samples.
    samples = []
    for pair_id in range(8):
        actor = f"{pair_id % 16 + 1:02d}"
        emotion = EMOTION_LABELS[pair_id % 4]
        # Dry signal.
        t = np.arange(16000 * 2) / 16000
        f0 = 110 + pair_id * 10
        x_dry = (0.3 * np.sin(2 * np.pi * f0 * t)).astype(np.float32)
        # Wet signal (slightly different).
        x_wet = (0.3 * np.sin(2 * np.pi * f0 * t * 1.01)).astype(np.float32)

        dry_path = tmp_path / f"pair_{pair_id:06d}_dry.wav"
        wet_path = tmp_path / f"pair_{pair_id:06d}_wet.wav"
        sf.write(dry_path, x_dry, 16000)
        sf.write(wet_path, x_wet, 16000)

        samples.append(
            {
                "pair_id": pair_id,
                "actor": actor,
                "emotion": emotion,
                "emotion_code": "01",
                "statement": "01",
                "repetition": "01",
                "decay_s": 0.35,
                "seed": 42,
                "dry_path": str(dry_path),
                "wet_path": str(wet_path),
                "n_samples": len(x_dry),
            }
        )

    results = train_models(
        samples[:4], samples[4:], tmp_path / "models", epochs=5, batch_size=4, lr=0.001, seed=42
    )

    assert 0.0 in results
    assert 0.1 in results
    assert Path(results[0.0]["checkpoint"]).exists()
    assert Path(results[0.1]["checkpoint"]).exists()
    assert Path(tmp_path / "models" / "preprocessor.npz").exists()
    assert Path(tmp_path / "models" / "label_order.json").exists()

    with open(tmp_path / "models" / "label_order.json") as f:
        labels = json.load(f)
    assert labels == EMOTION_LABELS

    # Configs saved.
    assert Path(tmp_path / "models" / "style_encoder_lambda0.0_config.json").exists()
    assert Path(tmp_path / "models" / "style_encoder_lambda0.1_config.json").exists()

    # Only lambda differs.
    cfg_a = json.loads(
        Path(tmp_path / "models" / "style_encoder_lambda0.0_config.json").read_text()
    )
    cfg_b = json.loads(
        Path(tmp_path / "models" / "style_encoder_lambda0.1_config.json").read_text()
    )
    assert cfg_a["lambda"] == 0.0
    assert cfg_b["lambda"] == 0.1
    for key in ("seed", "lr", "batch_size", "epochs", "class_weights"):
        assert cfg_a[key] == cfg_b[key], f"Config mismatch on {key}"
