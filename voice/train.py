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
RAVDESS_URL = "https://zenodo.org/record/1188976/files/Audio_Speech_Actors_01-24.zip?download=1"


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
    """Download or extract RAVDESS, parse files, create actor splits.

    Returns a manifest dict with train/val/test file lists and metadata.
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)

    # Locate or download the zip.
    if zip_path is None:
        zip_path = dest / RAVDESS_ZIP_NAME
    zip_path = Path(zip_path)

    if not zip_path.exists():
        import urllib.request

        print(f"Downloading RAVDESS from {RAVDESS_URL} ...")
        urllib.request.urlretrieve(RAVDESS_URL, zip_path)
        print(f"Downloaded {zip_path} ({_sha256_file(zip_path)[:16]}...)")

    zip_hash = _sha256_file(zip_path)

    # Extract safely.
    extract_dir = dest / "ravdess_extracted"
    if not extract_dir.exists():
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

    # Find all WAV files recursively.
    wav_files = sorted(extract_dir.rglob("*.wav"))

    # Parse and filter.
    records = []
    skipped = []
    for wav in wav_files:
        parsed = _parse_ravdess_filename(wav.name)
        if parsed is None:
            skipped.append((wav.name, "unparseable filename"))
            continue
        if parsed["emotion_code"] not in KEEP_EMOTIONS:
            skipped.append((wav.name, f"emotion code {parsed['emotion_code']} not kept"))
            continue
        actor = parsed["actor"]
        if actor not in TRAIN_ACTORS + VAL_ACTORS + TEST_ACTORS:
            skipped.append((wav.name, f"actor {actor} outside 01-24"))
            continue
        records.append(
            {
                "path": str(wav),
                "actor": actor,
                "emotion_code": parsed["emotion_code"],
                "emotion": EMOTION_CODE_TO_LABEL[parsed["emotion_code"]],
                "statement": parsed["statement"],
                "repetition": parsed["repetition"],
                "intensity": parsed["intensity"],
                "vocal_channel": parsed["vocal_channel"],
            }
        )

    if skipped:
        print(f"Skipped {len(skipped)} files during parsing:")
        for name, reason in skipped[:20]:
            print(f"  {name}: {reason}")
        if len(skipped) > 20:
            print(f"  ... and {len(skipped) - 20} more")

    # Split by actor (no overlap).
    train_records = [r for r in records if r["actor"] in TRAIN_ACTORS]
    val_records = [r for r in records if r["actor"] in VAL_ACTORS]
    test_records = [r for r in records if r["actor"] in TEST_ACTORS]

    manifest = {
        "zip_hash": zip_hash,
        "zip_path": str(zip_path),
        "extract_dir": str(extract_dir),
        "emotion_labels": EMOTION_LABELS,
        "keep_emotion_codes": sorted(KEEP_EMOTIONS),
        "train_actors": TRAIN_ACTORS,
        "val_actors": VAL_ACTORS,
        "test_actors": TEST_ACTORS,
        "train": train_records,
        "val": val_records,
        "test": test_records,
        "n_train": len(train_records),
        "n_val": len(val_records),
        "n_test": len(test_records),
    }

    manifest_path = dest / "dataset_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"RAVDESS manifest: {manifest['n_train']} train, "
        f"{manifest['n_val']} val, {manifest['n_test']} test recordings"
    )
    print(f"Manifest saved to {manifest_path}")
    return manifest


def _deterministic_seed(actor: str, statement: str, repetition: str, decay: float) -> int:
    """Build a disjoint deterministic seed per recording and decay setting."""
    key = f"{actor}-{statement}-{repetition}-{decay}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big")


def _apply_simple_reverb(x: np.ndarray, decay_s: float, seed: int) -> np.ndarray:
    """Apply a simple exponential-decay reverberation to audio.

    This is Member 2's own augmentation code; it does not depend on Member 3.
    """
    _rng = np.random.default_rng(seed)
    fs = 16000
    n = len(x)

    # Exponentially decaying RIR.
    rir_len = int(decay_s * fs)
    t = np.arange(rir_len) / fs
    rir = np.exp(-t / (decay_s / 3.0))  # decay_s is approx RT60/6.91
    rir = rir / np.sqrt(np.sum(rir**2))  # normalize energy

    # Convolve and trim to source length.
    y = np.convolve(x, rir)[:n]
    return y


def augment_training(manifest: dict, out_dir: Path) -> list[dict]:
    """Generate paired dry and wet versions of each training recording.

    Wet versions use 0.35 s or 1.8 s decay, balanced per label.
    Wet audio is trimmed to source length.
    Returns list of paired sample dicts.
    """
    import soundfile as sf

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_records = manifest["train"]

    if not train_records:
        raise ValueError("No training records found in manifest — cannot augment.")

    # Balance decay settings per emotion label.
    label_groups = {label: [] for label in EMOTION_LABELS}
    for r in train_records:
        label_groups[r["emotion"]].append(r)

    samples = []
    pair_id = 0
    for label in EMOTION_LABELS:
        label_records = label_groups[label]
        for i, r in enumerate(label_records):
            actor = r["actor"]
            stmt = r["statement"]
            rep = r["repetition"]
            decay = DECAY_SETTINGS[i % len(DECAY_SETTINGS)]
            seed = _deterministic_seed(actor, stmt, rep, decay)

            src_path = Path(r["path"])
            try:
                x, sr = _load_audio_mono_16k(src_path)
            except Exception as exc:
                print(f"Warning: could not load {src_path}: {exc}")
                continue

            n = x.shape[0]

            # Dry version (original).
            dry_path = out_dir / f"pair_{pair_id:06d}_dry.wav"
            sf.write(dry_path, x, 16000)

            # Wet version (reverberated).
            y = _apply_simple_reverb(x.astype(np.float64), decay, seed).astype(np.float32)
            y = y[:n]  # trim to source length
            wet_path = out_dir / f"pair_{pair_id:06d}_wet.wav"
            sf.write(wet_path, y, 16000)

            samples.append(
                {
                    "pair_id": pair_id,
                    "actor": actor,
                    "emotion": r["emotion"],
                    "emotion_code": r["emotion_code"],
                    "statement": stmt,
                    "repetition": rep,
                    "decay_s": decay,
                    "seed": seed,
                    "dry_path": str(dry_path),
                    "wet_path": str(wet_path),
                    "n_samples": n,
                }
            )
            pair_id += 1

    if not samples:
        raise ValueError("No augmented samples were generated — check the source recordings.")

    # Save augmentation manifest.
    aug_manifest = {
        "n_pairs": len(samples),
        "decay_settings": DECAY_SETTINGS,
        "samples": samples,
    }
    with open(out_dir / "augmentation_manifest.json", "w") as f:
        json.dump(aug_manifest, f, indent=2)

    print(f"Generated {len(samples)} paired dry/wet samples in {out_dir}")
    return samples


def extract_style_features(x: np.ndarray) -> np.ndarray:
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
    import pyworld

    fs = 16000
    x64 = np.ascontiguousarray(x, dtype=np.float64)
    n = len(x64)
    duration_s = n / fs

    # WORLD pitch analysis.
    f0, t = pyworld.dio(x64, fs=fs, frame_period=10.0)
    f0 = pyworld.stonemask(x64, f0, t, fs=fs)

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

        data = np.load(path)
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
    """Train two style encoders differing only in lambda.

    Model A: lambda = 0
    Model B: lambda = 0.1

    Uses separate training pairs (actors 01-16) and validation pairs (actors 17-20).
    Preprocessor is fit on training features only.
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset

    device = _device()
    print(f"Using device: {device}")

    _set_seed(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Extract features for training samples.
    import soundfile as sf

    def extract_for_samples(samples):
        sample_features = []
        for s in samples:
            x_dry, sr = sf.read(s["dry_path"], always_2d=False)
            x_wet, _ = sf.read(s["wet_path"], always_2d=False)
            if x_dry.ndim > 1:
                x_dry = x_dry.mean(axis=1)
            if x_wet.ndim > 1:
                x_wet = x_wet.mean(axis=1)
            f_dry = extract_style_features(np.ascontiguousarray(x_dry.astype(np.float32)))
            f_wet = extract_style_features(np.ascontiguousarray(x_wet.astype(np.float32)))
            label = EMOTION_LABELS.index(s["emotion"])
            sample_features.append(
                {
                    "f_dry": f_dry,
                    "f_wet": f_wet,
                    "label": label,
                    "pair_id": s["pair_id"],
                    "actor": s["actor"],
                }
            )
        return sample_features

    train_features = extract_for_samples(train_samples)
    val_features = extract_for_samples(val_samples)

    if not train_features:
        raise ValueError("No training features extracted — cannot train.")
    if not val_features:
        raise ValueError("No validation features extracted — cannot validate.")

    # Fit preprocessor on training features only (dry + wet combined).
    all_train_features = []
    for sf_ in train_features:
        all_train_features.append(sf_["f_dry"])
        all_train_features.append(sf_["f_wet"])
    preprocessor = FeaturePreprocessor()
    preprocessor.fit(all_train_features)

    # Standardize training features.
    for sf_ in train_features:
        sf_["f_dry_std"] = preprocessor.transform(sf_["f_dry"])
        sf_["f_wet_std"] = preprocessor.transform(sf_["f_wet"])

    # Standardize validation features using the training-fitted preprocessor.
    for sf_ in val_features:
        sf_["f_dry_std"] = preprocessor.transform(sf_["f_dry"])
        sf_["f_wet_std"] = preprocessor.transform(sf_["f_wet"])

    # Save preprocessor.
    preprocessor.save(out_dir / "preprocessor.npz")
    with open(out_dir / "label_order.json", "w") as f:
        json.dump(EMOTION_LABELS, f)

    class PairedDataset(Dataset):
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            item = self.items[idx]
            return (
                torch.from_numpy(item["f_dry_std"]),
                torch.from_numpy(item["f_wet_std"]),
                torch.tensor(item["label"], dtype=torch.long),
            )

    train_dataset = PairedDataset(train_features)
    val_dataset = PairedDataset(val_features)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Class weights from training labels.
    train_labels = [sf_["label"] for sf_ in train_features]
    class_counts = np.bincount(train_labels, minlength=4)
    class_weights = 1.0 / (class_counts + 1e-8)
    class_weights = class_weights / class_weights.sum() * 4.0
    class_weight_tensor = torch.from_numpy(class_weights.astype(np.float32)).to(device)

    print(f"Train pairs: {len(train_features)}, Val pairs: {len(val_features)}")
    print(f"Class counts: {class_counts}")
    print(f"Class weights: {class_weights}")

    results = {}

    for lambda_val in (0.0, 0.1):
        # Same initialization for both models.
        _set_seed(seed)
        model = _build_style_encoder(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss(weight=class_weight_tensor)

        history = {"train_loss": [], "val_macro_f1": []}
        best_val_f1 = -1.0
        best_state = None

        for _epoch in range(epochs):
            model.train()
            epoch_losses = []
            for f_dry, f_wet, labels_batch in train_loader:
                f_dry = f_dry.to(device)
                f_wet = f_wet.to(device)
                labels_batch = labels_batch.to(device)

                optimizer.zero_grad()
                z_dry, logits_dry = model(f_dry)
                z_wet, logits_wet = model(f_wet)

                loss_cls_dry = criterion(logits_dry, labels_batch)
                loss_cls_wet = criterion(logits_wet, labels_batch)
                loss_cls = (loss_cls_dry + loss_cls_wet) / 2.0

                loss_cons = lambda_val * torch.mean((z_dry - z_wet) ** 2)
                loss = loss_cls + loss_cons

                loss.backward()
                optimizer.step()
                epoch_losses.append(loss.item())

            history["train_loss"].append(float(np.mean(epoch_losses)))

            # Validation macro-F1.
            model.eval()
            val_preds = []
            val_true = []
            with torch.no_grad():
                for f_dry, f_wet, labels_batch in val_loader:
                    f_dry = f_dry.to(device)
                    f_wet = f_wet.to(device)
                    labels_batch = labels_batch.to(device)
                    _, logits_dry = model(f_dry)
                    val_preds.extend(torch.argmax(logits_dry, dim=1).cpu().tolist())
                    val_true.extend(labels_batch.cpu().tolist())

            # Macro-F1 computation.
            f1s = []
            for cls in range(4):
                tp = sum(
                    1 for p, t in zip(val_preds, val_true, strict=True) if p == cls and t == cls
                )
                fp = sum(
                    1 for p, t in zip(val_preds, val_true, strict=True) if p == cls and t != cls
                )
                fn = sum(
                    1 for p, t in zip(val_preds, val_true, strict=True) if p != cls and t == cls
                )
                prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
                f1s.append(f1)
            macro_f1 = float(np.mean(f1s))
            history["val_macro_f1"].append(macro_f1)

            if macro_f1 > best_val_f1:
                best_val_f1 = macro_f1
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

        # Load best checkpoint.
        model.load_state_dict(best_state)
        model_name = f"style_encoder_lambda{lambda_val}"
        ckpt_path = out_dir / f"{model_name}.pt"
        torch.save(model.state_dict(), ckpt_path)

        # Save training config.
        config = {
            "lambda": lambda_val,
            "seed": seed,
            "lr": lr,
            "batch_size": batch_size,
            "epochs": epochs,
            "class_weights": class_weights.tolist(),
            "best_val_macro_f1": best_val_f1,
            "history": history,
            "device": device,
        }
        config_path = out_dir / f"{model_name}_config.json"
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)

        results[lambda_val] = {
            "model": model,
            "config": config,
            "checkpoint": str(ckpt_path),
            "best_val_macro_f1": best_val_f1,
        }

        print(f"lambda = {lambda_val}: best val macro-F1 = {best_val_f1:.4f}")
        print(f"  Checkpoint saved to {ckpt_path}")

    print(
        f"Trained style encoders: lambda=0 F1={results[0.0]['best_val_macro_f1']:.4f}, "
        f"lambda=0.1 F1={results[0.1]['best_val_macro_f1']:.4f}"
    )
    return results


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Member 2 training pipeline")
    parser.add_argument("--dest", default="reports/voice", help="Output directory")
    parser.add_argument("--zip", default=None, help="Path to RAVDESS zip")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    manifest = prepare_dataset(dest, Path(args.zip) if args.zip else None)
    train_samples = augment_training(manifest, dest / "augmented")

    # Build validation pairs from validation actors (17-20) using the same
    # augmentation settings. Validation actors are NOT augmented here — we use
    # their original dry recordings as both dry and wet for validation pairing,
    # since the paired consistency experiment is defined on training actors.
    # Instead, create validation pairs from the validation manifest records.
    val_samples = []
    pair_id = 0
    import soundfile as sf

    for r in manifest["val"]:
        src_path = Path(r["path"])
        try:
            x, sr = _load_audio_mono_16k(src_path)
        except Exception as exc:
            print(f"Warning: could not load validation file {src_path}: {exc}")
            continue
        n = x.shape[0]

        # Dry version.
        dry_path = dest / "augmented" / f"val_pair_{pair_id:06d}_dry.wav"
        sf.write(dry_path, x, 16000)

        # Wet version: use the default 0.35s decay with a deterministic seed.
        decay = DECAY_SETTINGS[0]
        seed = _deterministic_seed(r["actor"], r["statement"], r["repetition"], decay)
        y = _apply_simple_reverb(x.astype(np.float64), decay, seed).astype(np.float32)
        y = y[:n]
        wet_path = dest / "augmented" / f"val_pair_{pair_id:06d}_wet.wav"
        sf.write(wet_path, y, 16000)

        val_samples.append(
            {
                "pair_id": pair_id,
                "actor": r["actor"],
                "emotion": r["emotion"],
                "emotion_code": r["emotion_code"],
                "statement": r["statement"],
                "repetition": r["repetition"],
                "decay_s": decay,
                "seed": seed,
                "dry_path": str(dry_path),
                "wet_path": str(wet_path),
                "n_samples": n,
            }
        )
        pair_id += 1

    if not val_samples:
        raise ValueError(
            "No validation samples could be created — check validation actor recordings."
        )

    results = train_models(
        train_samples,
        val_samples,
        dest / "models",
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )

    # Save combined results summary.
    summary = {
        "n_train_pairs": len(train_samples),
        "n_val_pairs": len(val_samples),
        "n_train_actors": len(TRAIN_ACTORS),
        "n_val_actors": len(VAL_ACTORS),
        "n_test_actors": len(TEST_ACTORS),
        "lambda_0_val_f1": results[0.0]["best_val_macro_f1"],
        "lambda_0_1_val_f1": results[0.1]["best_val_macro_f1"],
    }
    with open(dest / "training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Training complete. Results in {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
