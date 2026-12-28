"""Member 2 • Fit paired and baseline style encoders from actor splits."""

import hashlib
import json
import math
import zipfile
from pathlib import Path

import numpy as np

# RAVDESS emotion codes to keep: 01 neutral, 03 happy, 04 sad, 05 angry
KEEP_EMOTIONS = {"01", "03", "04", "05"}
EMOTION_CODE_TO_LABEL = {
    "01": "neutral",
    "03": "happy",
    "04": "sad",
    "05": "angry",
}
EMOTION_LABELS = ["neutral", "happy", "sad", "angry"]

# Actor splits
TRAIN_ACTORS = [f"{i:02d}" for i in range(1, 17)]
VAL_ACTORS = [f"{i:02d}" for i in range(17, 21)]
TEST_ACTORS = [f"{i:02d}" for i in range(21, 25)]

# Decay settings for reverberation augmentation (seconds)
DECAY_SETTINGS = [0.35, 1.8]

RAVDESS_ZIP_NAME = "Audio_Speech_Actors_01-24.zip"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_ravdess_filename(name: str) -> dict | None:
    """Parse a RAVDESS filename into its seven fields.

    Format: modality-vocal_channel-emotion-intensity-statement-repetition-actor
    Example: 03-01-04-01-02-01-12.wav
    """
    stem = Path(name).stem
    parts = stem.split("-")
    if len(parts) != 7:
        return None
    return {
        "modality": parts[0],
        "vocal_channel": parts[1],
        "emotion_code": parts[2],
        "intensity": parts[3],
        "statement": parts[4],
        "repetition": parts[5],
        "actor": parts[6],
    }


def _load_audio_mono_16k(path: Path) -> tuple[np.ndarray, int]:
    """Load a WAV file and return mono float32 audio at 16 kHz.

    If the source is stereo, channels are averaged. If the sample rate is not
    16 kHz, the audio is resampled using scipy.signal.resample_poly.
    Raises ValueError if the file cannot be loaded or decoded.
    """
    import soundfile as sf
    from scipy import signal

    x, sr = sf.read(path, always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    x = np.ascontiguousarray(x.astype(np.float32))

    if sr != 16000:
        gcd = math.gcd(sr, 16000)
        x = signal.resample_poly(x, 16000 // gcd, sr // gcd)
        x = np.ascontiguousarray(x.astype(np.float32))
        sr = 16000

    return x, sr


def prepare_dataset(dest: Path, zip_path: Path | None = None) -> dict:
    """Compatibility manifest. Read names only and never extract held-out recordings."""
    from .recovery_data import inspect_archive

    dest.mkdir(parents=True, exist_ok=True)
    path = zip_path or dest / RAVDESS_ZIP_NAME
    rows = inspect_archive(path)
    manifest = {"zip_path": str(path), "zip_hash": _sha256_file(path)}
    for split in ("train", "val", "test"):
        manifest[split] = [r for r in rows if r["split"] == split]
        manifest[f"n_{split}"] = len(manifest[split])
    (dest / "dataset_manifest.json").write_text(json.dumps(manifest))
    return manifest


def _deterministic_seed(actor: str, statement: str, repetition: str, decay: float) -> int:
    """Build a disjoint deterministic seed per recording and decay setting."""
    key = f"{actor}-{statement}-{repetition}-{decay}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big")


def augment_training(manifest: dict, out_dir: Path) -> list[dict]:
    """Compatibility WAV export for training fixtures. Recovery uses in-memory pairs."""
    import io

    import soundfile as sf

    from .recovery_data import assignment, pair, parse

    out_dir.mkdir(parents=True, exist_ok=True)
    samples = []
    for i, r in enumerate(manifest["train"]):
        if r["actor"] not in TRAIN_ACTORS:
            raise ValueError("Training actors only")
        if "member" in r:
            if parse(r["member"]) != r:
                raise ValueError("Invalid member")
            with zipfile.ZipFile(manifest["zip_path"]) as z:
                source = io.BytesIO(z.read(r["member"]))
        else:
            source = r["path"]
            uid = "-".join(
                [
                    "03",
                    "01",
                    r["emotion_code"],
                    r.get("intensity", "01"),
                    r["statement"],
                    r["repetition"],
                    r["actor"],
                ]
            )
            r = parse(f"Actor_{r['actor']}/{uid}.wav")
        row = assignment(r)
        x, sr = _load_audio_mono_16k(source)
        for view, audio in zip(("dry", "wet"), pair(x, row["decay"], row["seed"]), strict=True):
            path = out_dir / f"pair_{i:06}_{view}.wav"
            sf.write(path, audio, sr, subtype="FLOAT")
            row[f"{view}_path"] = str(path)
        samples.append(dict(row, pair_id=i, n_samples=len(x), decay_s=row["decay"]))
    if not samples:
        raise ValueError("No pairs")
    (out_dir / "augmentation_manifest.json").write_text(
        json.dumps(dict(samples=samples, n_pairs=len(samples)))
    )
    return samples


def extract_style_features(x: np.ndarray, *, f0: np.ndarray | None = None) -> np.ndarray:
    """Extract exactly 10 style features from audio.

    Dimensions:
      0  mean of voiced log F0
      1  std of voiced log F0
      2  10th percentile of voiced log F0
      3  90th percentile of voiced log F0
      4  mean frame log RMS
      5  std frame log RMS
      6  10th percentile of frame log RMS
      7  90th percentile of frame log RMS
      8  voiced fraction
      9  duration in seconds
    """
    from . import prosody

    fs = 16000
    x64 = np.ascontiguousarray(x, dtype=np.float64)
    n = len(x64)
    duration_s = n / fs

    if f0 is None:
        f0, _ = prosody.pitch(x64)

    voiced = f0 > 0
    voiced_f0 = f0[voiced]

    # Log F0 statistics (only on voiced frames).
    if len(voiced_f0) > 0:
        log_f0 = np.log(voiced_f0)
        f0_mean = float(np.mean(log_f0))
        f0_std = float(np.std(log_f0))
        f0_p10 = float(np.percentile(log_f0, 10))
        f0_p90 = float(np.percentile(log_f0, 90))
    else:
        f0_mean = f0_std = f0_p10 = f0_p90 = float("nan")

    # Frame-level RMS.
    hop_samples = int(round(10.0 / 1000.0 * fs))
    n_frames = max(1, int(round(duration_s * 1000.0 / 10.0)))
    log_rms_values = []
    for i in range(n_frames):
        start = i * hop_samples
        end = min(start + hop_samples, n)
        if end > start:
            rms = float(np.sqrt(np.mean(np.square(x64[start:end], dtype=np.float64))))
        else:
            rms = 0.0
        log_rms_values.append(math.log(max(rms, 1e-8)))

    log_rms_arr = np.array(log_rms_values)
    rms_mean = float(np.mean(log_rms_arr))
    rms_std = float(np.std(log_rms_arr))
    rms_p10 = float(np.percentile(log_rms_arr, 10))
    rms_p90 = float(np.percentile(log_rms_arr, 90))

    voiced_fraction = float(np.mean(voiced)) if len(voiced) > 0 else 0.0

    features = np.array(
        [
            f0_mean,
            f0_std,
            f0_p10,
            f0_p90,
            rms_mean,
            rms_std,
            rms_p10,
            rms_p90,
            voiced_fraction,
            duration_s,
        ],
        dtype=np.float32,
    )
    return features


class FeaturePreprocessor:
    """Median imputation + standardization fit on training data only."""

    def __init__(self):
        self.medians = None
        self.means = None
        self.stds = None
        self.feature_names = [
            "mean_log_f0_voiced",
            "std_log_f0_voiced",
            "p10_log_f0_voiced",
            "p90_log_f0_voiced",
            "mean_frame_log_rms",
            "std_frame_log_rms",
            "p10_frame_log_rms",
            "p90_frame_log_rms",
            "voiced_fraction",
            "duration_s",
        ]

    def fit(self, features: list) -> None:
        """Fit imputation and standardization statistics on training features only."""
        X = np.stack(features, axis=0).astype(np.float64)
        self.medians = np.nanmedian(X, axis=0)
        self.means = np.nanmean(X, axis=0)
        self.stds = np.nanstd(X, axis=0)
        # Avoid division by zero.
        self.stds = np.where(self.stds < 1e-8, 1.0, self.stds)

    def transform(self, features: np.ndarray) -> np.ndarray:
        """Apply median imputation then standardization."""
        x = np.asarray(features, dtype=np.float64).copy()
        # Median imputation for NaN.
        for i in range(x.shape[-1]):
            nan_mask = np.isnan(x[..., i])
            if np.any(nan_mask):
                x[..., i] = np.where(nan_mask, self.medians[i], x[..., i])
        # Standardize.
        x = (x - self.means) / self.stds
        return x.astype(np.float32)

    def save(self, path: Path) -> None:
        np.savez(
            path,
            medians=self.medians,
            means=self.means,
            stds=self.stds,
            feature_names=np.array(self.feature_names),
        )

    @classmethod
    def load(cls, path: Path) -> "FeaturePreprocessor":
        import numpy as np

        data = np.load(path, allow_pickle=False)
        pre = cls()
        pre.medians = data["medians"]
        pre.means = data["means"]
        pre.stds = data["stds"]
        pre.feature_names = [str(n) for n in data["feature_names"]]
        return pre


def _set_seed(seed: int = 42) -> None:
    import random as _r

    import torch

    _r.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _build_style_encoder(device: str | None = None):
    """Build the style encoder: 10 -> 16 ReLU -> 8 -> 4."""

    if device is None:
        device = _device()
    import torch.nn as nn

    class StyleEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(10, 16),
                nn.ReLU(),
                nn.Linear(16, 8),
            )
            self.classifier = nn.Linear(8, 4)

        def forward(self, x):
            z = self.encoder(x)  # (B, 8)
            logits = self.classifier(z)  # (B, 4)
            return z, logits

    model = StyleEncoder().to(device)
    return model


def train_models(
    train_samples: list[dict],
    val_samples: list[dict],
    out_dir: Path,
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 0.001,
    seed: int = 42,
) -> dict:
    """Legacy synthetic WAV adapter. Use the recovery notebook for the controlled study."""
    from .recovery_fit import fit

    samples = train_samples + val_samples
    if (
        any(r["actor"] not in TRAIN_ACTORS for r in train_samples)
        or any(r["actor"] not in TRAIN_ACTORS + VAL_ACTORS for r in val_samples)
        or ({r["actor"] for r in train_samples} & {r["actor"] for r in val_samples})
    ):
        raise ValueError("Invalid actor split")
    raw = np.array(
        [
            [
                extract_style_features(_load_audio_mono_16k(r[key])[0])
                for key in ("dry_path", "wet_path")
            ]
            for r in samples
        ]
    )
    mask = np.arange(len(raw)) < len(train_samples)
    pre = FeaturePreprocessor()
    pre.fit(raw[mask].reshape(-1, 10))
    y = np.array([EMOTION_LABELS.index(r["emotion"]) for r in samples])
    return fit(pre.transform(raw), y, mask, pre, out_dir, seed, epochs, batch_size, lr)


if __name__ == "__main__":
    raise SystemExit(
        "Use notebooks/PRISM_Voice_Recovery_B.ipynb with a verified local archive."
    )
