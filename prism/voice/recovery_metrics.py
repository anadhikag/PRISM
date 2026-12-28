"""Validation diagnostics for frozen style encoders."""

import numpy as np

from . import recovery_data as data
from .train import FeaturePreprocessor


def probes(rows, z, *, score_split="val"):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    mask = data.partition(rows, score_split).repeat(2)
    if z.shape != (len(rows), 2, 8) or not np.isfinite(z).all():
        raise ValueError("Both views required")
    x = z.reshape(-1, 8)
    y = np.tile([0, 1], len(rows))
    models = dict(
        logistic=make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, random_state=42)
        ),
        forest=RandomForestClassifier(
            n_estimators=300, max_depth=4, class_weight="balanced", random_state=42
        ),
    )
    return {
        name: float(
            balanced_accuracy_score(y[~mask], clf.fit(x[mask], y[mask]).predict(x[~mask]))
        )
        for name, clf in models.items()
    }


def representation(z):
    delta = z[:, 0] - z[:, 1]
    sd = z.std(axis=(0, 1))
    distances = np.linalg.norm(delta, axis=1)
    return dict(
        mse=float(np.mean(delta**2)),
        euclidean=float(distances.mean()),
        mean_norm=float(np.linalg.norm(z, axis=2).mean()),
        dimension_sd=sd.tolist(),
        near_constant=float((sd < 1e-5).mean()),
    )


def groups(rows, key):
    values = np.array([r[key] for r in rows])
    return {v: values == v for v in sorted(set(values))}


def distributions(rows, raw):
    names = FeaturePreprocessor().feature_names
    result = {}
    for split, subset in groups(rows, "split").items():
        ids = [r for r in rows if r["split"] == split]
        for key in ("actor", "emotion"):
            for group, index in groups(ids, key).items():
                for j, view in enumerate(("dry", "wet")):
                    stats = {}
                    for name, col in zip(names, raw[subset][index, j].T, strict=True):
                        valid = col[np.isfinite(col)]
                        stats[name] = (
                            dict(
                                n=len(valid),
                                mean=float(valid.mean()),
                                sd=float(valid.std()),
                                percentiles=np.percentile(valid, [10, 50, 90]).tolist(),
                            )
                            if len(valid)
                            else dict(n=0)
                        )
                    result[f"{split}/{key}/{group}/{view}"] = stats
    return result


def emotion(y, pred):
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    matrix = confusion_matrix(y, pred, labels=range(4))
    p, r, f, n = precision_recall_fscore_support(y, pred, labels=range(4), zero_division=0)
    return dict(
        macro_f1=float(f.mean()),
        precision=p.tolist(),
        recall=r.tolist(),
        f1=f.tolist(),
        support=n.tolist(),
        predicted=matrix.sum(axis=0).tolist(),
        confusion=matrix.tolist(),
        angry_fp=int(matrix[:3, 3].sum()),
        angry_fn=int(matrix[3, :3].sum()),
    )


def evaluate(model, rows, x, y, *, score_split="val"):
    import torch

    mask = data.partition(rows, score_split)
    validation = [r for r in rows if r["split"] == score_split]
    with torch.inference_mode():
        z, logits = model.eval().requires_grad_(False)(torch.from_numpy(x))
    z = z.numpy()
    metrics = {**probes(rows, z, score_split=score_split), **representation(z[~mask])}
    distances = np.linalg.norm(z[~mask, 0] - z[~mask, 1], axis=1)
    metrics["largest_distance_uid"] = validation[distances.argmax()]["uid"]
    for j, view in enumerate(("dry", "wet")):
        pred = logits[~mask, j].argmax(1).numpy()
        scores = emotion(y[~mask], pred)
        for key in ("actor", "intensity"):
            scores[key] = {
                value: emotion(y[~mask][idx], pred[idx])
                for value, idx in groups(validation, key).items()
            }
        metrics[view] = scores
        metrics[view + "_f1"] = scores["macro_f1"]
    return metrics


def summarize(records):
    keys = (
        "dry_f1",
        "wet_f1",
        "logistic",
        "forest",
        "mse",
        "euclidean",
        "mean_norm",
        "near_constant",
        "train_loss",
        "val_loss",
    )
    records = sorted(records, key=lambda r: (r["seed"], r["lambda"]))
    keys = tuple(k for k in keys if k in records[0])
    changes = []
    for seed in sorted({r["seed"] for r in records}):
        a, b = sorted((r for r in records if r["seed"] == seed), key=lambda r: r["lambda"])
        if (a["lambda"], b["lambda"]) != (0.0, 0.1):
            raise ValueError("Missing matched condition")
        changes.append({"seed": seed, **{k: b[k] - a[k] for k in keys}})
    summary = {}
    for name, group in [
        ("baseline", records[::2]),
        ("paired", records[1::2]),
        ("paired_minus_baseline", changes),
    ]:
        summary[name] = {}
        for k in keys:
            values = [r[k] for r in group]
            summary[name][k] = dict(
                mean=float(np.mean(values)), sample_sd=float(np.std(values, ddof=1))
            )
    if "dimension_sd" in records[0]:
        for key in (
            "dimension_sd",
            "dry.precision",
            "dry.recall",
            "dry.f1",
            "wet.precision",
            "wet.recall",
            "wet.f1",
        ):
            values = np.array(
                [
                    r[key] if "." not in key else r[key.split(".")[0]][key.split(".")[1]]
                    for r in records
                ]
            )
            delta = values[1::2] - values[::2]
            for change, v in zip(changes, delta, strict=True):
                change[key] = v.tolist()
            for name, group in zip(summary, (values[::2], values[1::2], delta), strict=True):
                summary[name][key] = dict(
                    mean=group.mean(0).tolist(), sample_sd=group.std(0, ddof=1).tolist()
                )
    for r in changes:
        r["wet_tradeoff"] = r["wet_f1"] < -0.02
    return dict(
        changes=changes,
        aggregate=summary,
        mean_wet_tradeoff=summary["paired_minus_baseline"]["wet_f1"]["mean"] < -0.02,
    )
