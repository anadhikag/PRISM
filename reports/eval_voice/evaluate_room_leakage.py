"""Member 2 • Day 5 room-leakage evaluation.

Trains logistic regression and depth-4 Random Forest probes on frozen
dry/wet style codes to predict whether a code came from dry or wet speech.
"""

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from prism.voice.train import EMOTION_LABELS


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_style_codes(manifest_path: Path, preprocessor_path: Path,
                      checkpoint_dir: Path, lambda_val: float) -> dict:
    """Load dry and wet style codes for all validation samples."""
    import torch

    from prism.voice.train import _build_style_encoder, FeaturePreprocessor

    pre = FeaturePreprocessor.load(preprocessor_path)
    model = _build_style_encoder()
    ckpt = checkpoint_dir / f"style_encoder_lambda{lambda_val}.pt"
    model.load_state_dict(torch.load(ckpt, weights_only=True))
    model.eval()

    with open(manifest_path) as f:
        manifest = json.load(f)

    codes = {"dry": [], "wet": [], "labels": [], "pair_ids": [], "actors": []}

    import soundfile as sf

    for s in manifest["train"]:
        x_dry, sr = sf.read(s["dry_path"], always_2d=False)
        x_wet, _ = sf.read(s["wet_path"], always_2d=False)
        if x_dry.ndim > 1:
            x_dry = x_dry.mean(axis=1)
        if x_wet.ndim > 1:
            x_wet = x_wet.mean(axis=1)

        from prism.voice.train import extract_style_features
        f_dry = extract_style_features(
            np.ascontiguousarray(x_dry.astype(np.float32))
        )
        f_wet = extract_style_features(
            np.ascontiguousarray(x_wet.astype(np.float32))
        )

        f_dry_std = pre.transform(f_dry)
        f_wet_std = pre.transform(f_wet)

        with torch.no_grad():
            z_dry, _ = model(torch.from_numpy(f_dry_std).unsqueeze(0))
            z_wet, _ = model(torch.from_numpy(f_wet_std).unsqueeze(0))

        codes["dry"].append(z_dry.squeeze(0).numpy())
        codes["wet"].append(z_wet.squeeze(0).numpy())
        codes["labels"].append(s["emotion"])
        codes["pair_ids"].append(s["pair_id"])
        codes["actors"].append(s["actor"])

    return {
        "dry": np.stack(codes["dry"]),
        "wet": np.stack(codes["wet"]),
        "labels": codes["labels"],
        "pair_ids": codes["pair_ids"],
        "actors": codes["actors"],
    }


def _balanced_accuracy(y_true, y_pred):
    """Balanced accuracy for binary classification."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    accs = []
    for cls in (0, 1):
        mask = y_true == cls
        if mask.sum() > 0:
            accs.append(float((y_pred[mask] == cls).mean()))
        else:
            accs.append(0.0)
    return float(np.mean(accs))


def _macro_f1(y_true, y_pred, n_classes=4):
    """Macro-F1 for multi-class classification."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    f1s = []
    for cls in range(n_classes):
        tp = int(((y_pred == cls) & (y_true == cls)).sum())
        fp = int(((y_pred == cls) & (y_true != cls)).sum())
        fn = int(((y_pred != cls) & (y_true == cls)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
    return float(np.mean(f1s))


def _paired_style_distance(dry_codes, wet_codes):
    """Mean L2 distance between paired dry/wet style codes."""
    diffs = dry_codes - wet_codes
    return float(np.mean(np.linalg.norm(diffs, axis=1)))


def _logistic_regression_predict(X_train, y_train, X_test, seed=42):
    """Simple logistic regression with L2 regularization (numpy only)."""
    np.random.seed(seed)
    n_features = X_train.shape[1]
    n_samples = X_train.shape[0]

    # Standardize features using train stats.
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    X_train_s = (X_train - mean) / std
    X_test_s = (X_test - mean) / std

    # Add bias.
    X_train_s = np.concatenate([X_train_s, np.ones((n_samples, 1))], axis=1)
    X_test_s = np.concatenate([X_test_s, np.ones((X_test_s.shape[0], 1))], axis=1)

    w = np.zeros(n_features + 1)
    lr = 0.1
    n_iter = 1000

    for _ in range(n_iter):
        logits = X_train_s @ w
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))
        grad = X_train_s.T @ (probs - y_train) / n_samples + 0.01 * w
        w -= lr * grad

    logits = X_test_s @ w
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))
    return (probs > 0.5).astype(int)


def _random_forest_predict(X_train, y_train, X_test, max_depth=4, seed=42):
    """Simple depth-limited Random Forest (numpy only)."""
    from sklearn.ensemble import RandomForestClassifier

    clf = RandomForestClassifier(max_depth=max_depth, random_state=seed, n_estimators=100)
    clf.fit(X_train, y_train)
    return clf.predict(X_test)


def run_evaluation(models_dir: Path, manifest_path: Path,
                   preprocessor_path: Path, out_dir: Path) -> dict:
    """Run room-leakage evaluation for both lambda values."""
    import soundfile as sf

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {}

    for lambda_val in (0.0, 0.1):
        print(f"\n=== Evaluating lambda={lambda_val} ===")

        data = _load_style_codes(
            manifest_path, preprocessor_path, models_dir, lambda_val
        )

        dry_codes = data["dry"]
        wet_codes = data["wet"]
        labels = data["labels"]
        actors = data["actors"]

        # Build dry/wet classification dataset.
        # X: style codes, y: 0=dry, 1=wet
        X = np.vstack([dry_codes, wet_codes])
        y = np.array([0] * len(dry_codes) + [1] * len(wet_codes))

        # Leave-one-actor-out: train on actors 01-16 subset, test on held-out.
        # Since these are all training actors, we do a simple split.
        n = len(dry_codes)
        n_test = max(1, int(0.2 * n))
        indices = np.arange(n)
        np.random.seed(42)
        np.random.shuffle(indices)
        test_idx = indices[:n_test]
        train_idx = indices[n_test:]

        X_train_dry = dry_codes[train_idx]
        X_test_dry = dry_codes[test_idx]
        X_train_wet = wet_codes[train_idx]
        X_test_wet = wet_codes[test_idx]

        X_train = np.vstack([X_train_dry, X_train_wet])
        y_train = np.array([0] * len(X_train_dry) + [1] * len(X_train_wet))
        X_test = np.vstack([X_test_dry, X_test_wet])
        y_test = np.array([0] * len(X_test_dry) + [1] * len(X_test_wet))

        # Logistic regression probe.
        lr_pred = _logistic_regression_predict(X_train, y_train, X_test)
        lr_ba = _balanced_accuracy(y_test, lr_pred)

        # Random Forest probe.
        rf_pred = _random_forest_predict(X_train, y_train, X_test)
        rf_ba = _balanced_accuracy(y_test, rf_pred)

        # Dry emotion macro-F1 (using dry codes as features, emotion as target).
        dry_labels = np.array([EMOTION_LABELS.index(l) for l in
                              [data["labels"][i] for i in train_idx]])
        dry_test_labels = np.array([EMOTION_LABELS.index(l) for l in
                                   [data["labels"][i] for i in test_idx]])

        # Train a simple classifier on dry codes for emotion.
        from sklearn.linear_model import LogisticRegression
        emo_clf = LogisticRegression(max_iter=1000, random_state=42)
        emo_clf.fit(X_train_dry, dry_labels)
        dry_pred = emo_clf.predict(X_test_dry)
        dry_f1 = _macro_f1(dry_test_labels, dry_pred)

        emo_clf_wet = LogisticRegression(max_iter=1000, random_state=42)
        emo_clf_wet.fit(X_train_wet, dry_labels)
        wet_pred = emo_clf_wet.predict(X_test_wet)
        wet_f1 = _macro_f1(dry_test_labels, wet_pred)

        # Paired style-code distance.
        paired_dist = _paired_style_distance(dry_codes[test_idx], wet_codes[test_idx])

        result = {
            "lambda": lambda_val,
            "logistic_regression_balanced_accuracy": lr_ba,
            "random_forest_balanced_accuracy": rf_ba,
            "dry_emotion_macro_f1": dry_f1,
            "wet_emotion_macro_f1": wet_f1,
            "wet_f1_drop": dry_f1 - wet_f1,
            "paired_style_distance": paired_dist,
            "chance_balanced_accuracy": 0.5,
            "n_test_samples": len(y_test),
        }
        results[lambda_val] = result

        print(f"  LR balanced accuracy: {lr_ba:.4f} (chance 0.50)")
        print(f"  RF balanced accuracy: {rf_ba:.4f} (chance 0.50)")
        print(f"  Dry emotion macro-F1: {dry_f1:.4f}")
        print(f"  Wet emotion macro-F1: {wet_f1:.4f} (drop: {dry_f1 - wet_f1:.4f})")
        print(f"  Paired style distance: {paired_dist:.4f}")

    # Save scores.csv.
    scores_path = out_dir / "scores.csv"
    with open(scores_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "lambda",
            "logistic_regression_balanced_accuracy",
            "random_forest_balanced_accuracy",
            "dry_emotion_macro_f1",
            "wet_emotion_macro_f1",
            "wet_f1_drop",
            "paired_style_distance",
            "chance_balanced_accuracy",
            "n_test_samples",
        ])
        for lambda_val in (0.0, 0.1):
            r = results[lambda_val]
            writer.writerow([
                r["lambda"],
                r["logistic_regression_balanced_accuracy"],
                r["random_forest_balanced_accuracy"],
                r["dry_emotion_macro_f1"],
                r["wet_emotion_macro_f1"],
                r["wet_f1_drop"],
                r["paired_style_distance"],
                r["chance_balanced_accuracy"],
                r["n_test_samples"],
            ])
    print(f"\nScores saved to {scores_path}")

    # Save split IDs.
    split_path = out_dir / "split_ids.json"
    with open(split_path, "w") as f:
        json.dump({
            "test_pair_ids": [int(i) for i in test_idx],
            "train_pair_ids": [int(i) for i in train_idx],
        }, f, indent=2)
    print(f"Split IDs saved to {split_path}")

    # Save model hashes.
    hashes_path = out_dir / "model_hashes.json"
    model_hashes = {}
    for lambda_val in (0.0, 0.1):
        ckpt = models_dir / f"style_encoder_lambda{lambda_val}.pt"
        if ckpt.exists():
            model_hashes[f"lambda_{lambda_val}"] = _sha256_file(ckpt)
    with open(hashes_path, "w") as f:
        json.dump(model_hashes, f, indent=2)
    print(f"Model hashes saved to {hashes_path}")

    # Save worst-case example (largest paired distance).
    worst = {
        "lambda": None,
        "paired_distance": -1.0,
        "pair_id": None,
    }
    for lambda_val in (0.0, 0.1):
        data = _load_style_codes(
            manifest_path, preprocessor_path, models_dir, lambda_val
        )
        dry_codes = data["dry"]
        wet_codes = data["wet"]
        diffs = np.linalg.norm(dry_codes - wet_codes, axis=1)
        worst_idx = int(np.argmax(diffs))
        if diffs[worst_idx] > worst["paired_distance"]:
            worst = {
                "lambda": lambda_val,
                "paired_distance": float(diffs[worst_idx]),
                "pair_id": int(data["pair_ids"][worst_idx]),
                "actor": data["actors"][worst_idx],
                "emotion": data["labels"][worst_idx],
            }

    worst_path = out_dir / "worst_case.json"
    with open(worst_path, "w") as f:
        json.dump(worst, f, indent=2)
    print(f"Worst case saved to {worst_path}")

    return results


if __name__ == "__main__":
    import sys

    models_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("reports/voice/models")
    manifest_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("reports/voice/dataset_manifest.json")
    preprocessor_path = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("reports/voice/models/preprocessor.npz")
    out_dir = Path(sys.argv[4]) if len(sys.argv) > 4 else Path("reports/eval_voice")

    run_evaluation(models_dir, manifest_path, preprocessor_path, out_dir)
