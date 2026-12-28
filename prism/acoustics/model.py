"""Load the locally trained room classifier once per process and apply it."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

import contracts as ct
from prism.acoustics import assets, features

LABELS = {"dry": "dry", "bedroom": "short", "hall": "medium", "cathedral": "long"}


def paths(root: Path) -> tuple[Path, Path]:
    return root / "model" / "room_rf.joblib", root / "model" / "model.json"


@lru_cache(maxsize=2)
def load(root: Path):
    """joblib files execute code on load. Only load a model you trained yourself."""
    weights, card = paths(root)
    if not weights.is_file() or not card.is_file():
        assets.seed_from_bundle(root)
    if not weights.is_file() or not card.is_file():
        raise ct.MissingWeights(
            "Room classifier not trained. Run python -m prism.acoustics.train"
        )
    meta = json.loads(card.read_text("utf-8"))
    if assets.sha256(weights) != meta["sha256"] or meta["feature_version"] != features.VERSION:
        raise ct.MissingWeights("Room classifier does not match its model.json. Retrain it.")
    try:
        import joblib
        import sklearn
    except ImportError as exc:
        raise ct.MissingWeights("Install prism/acoustics/requirements.txt") from exc
    if sklearn.__version__ != meta["sklearn"]:
        raise ct.MissingWeights(f"Classifier needs scikit-learn {meta['sklearn']}")
    return joblib.load(weights)


def predict_room(forest, x: np.ndarray) -> str | None:
    """Average class probabilities over audible windows. Silence has no estimate."""
    rows = [features.extract(w) for w in features.windows(x) if np.abs(w).max() > 1e-4]
    if not rows:
        return None
    probability = forest.predict_proba(np.stack(rows)).mean(axis=0)
    return str(forest.classes_[int(probability.argmax())])
