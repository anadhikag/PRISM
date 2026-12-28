"""Matched CPU optimization and independent validation of selected weights."""

import hashlib
import json
import time

import numpy as np

from . import train


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")


def state_hash(model):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()


def loss(z, logits, y, criterion, coefficient):
    return (criterion(logits[:, 0], y) + criterion(logits[:, 1], y)) / 2 + coefficient * (
        z[:, 0] - z[:, 1]
    ).square().mean()


def fit(x, y, mask, pre, out, seed, epochs=30, batch_size=32, lr=0.001):
    import torch
    from sklearn.metrics import f1_score
    from torch.utils.data import DataLoader

    if not 1 <= epochs <= 30 or not np.isfinite(x).all():
        raise ValueError("Invalid training inputs")
    out.mkdir(parents=True, exist_ok=True)
    pre.save(out / "preprocessor.npz")
    save(out / "label_order.json", train.EMOTION_LABELS)
    counts = np.bincount(y[mask], minlength=4)
    if not counts.all():
        raise ValueError("Missing training class")
    weights = 1 / counts
    weights = weights / weights.sum() * 4
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
    tx, ty = torch.from_numpy(x), torch.tensor(y, dtype=torch.long)
    indices = np.flatnonzero(mask).tolist()
    results = {}
    for coefficient in (0.0, 0.1):
        start = time.perf_counter()
        train._set_seed(seed)
        model = train._build_style_encoder("cpu")
        initial = state_hash(model)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        loader = DataLoader(
            indices,
            batch_size=batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        )
        history = []
        orders = []
        best = -1
        name = f"style_encoder_lambda{coefficient}"
        checkpoint = out / f"{name}.pt"
        reference = out / f"{name}_validation.npy"
        for epoch in range(1, epochs + 1):
            model.train()
            order = hashlib.sha256()
            for idx in loader:
                order.update(idx.numpy().astype("<i8").tobytes())
                optimizer.zero_grad()
                objective = loss(*model(tx[idx]), ty[idx], criterion, coefficient)
                objective.backward()
                optimizer.step()
            orders.append(order.hexdigest())
            model.eval()
            with torch.no_grad():
                train_loss = loss(*model(tx[mask]), ty[mask], criterion, coefficient).item()
                z, logits = model(tx[~mask])
                val_loss = loss(z, logits, ty[~mask], criterion, coefficient).item()
                dry, wet = [
                    float(
                        f1_score(
                            y[~mask],
                            view.argmax(1).numpy(),
                            labels=range(4),
                            average="macro",
                            zero_division=0,
                        )
                    )
                    for view in logits.unbind(1)
                ]
                history.append(
                    dict(
                        epoch=epoch,
                        train_loss=train_loss,
                        val_loss=val_loss,
                        dry_f1=dry,
                        wet_f1=wet,
                    )
                )
                if dry > best:
                    best, selected = dry, epoch
                    torch.save(model.state_dict(), checkpoint)
                    np.save(reference, logits.numpy())
        config = {
            "lambda": coefficient,
            "seed": seed,
            "lr": lr,
            "epochs": epochs,
            "batch_size": batch_size,
            "optimizer": "Adam",
            "class_weights": weights.tolist(),
            "initial_sha256": initial,
            "batch_sha256": orders,
            "history": history,
            "selected_epoch": selected,
            "best_val_macro_f1": best,
            "checkpoint_sha256": train._sha256_file(checkpoint),
            "seconds": time.perf_counter() - start,
        }
        if coefficient:
            baseline = results[0.0]["config"]
            if initial != baseline["initial_sha256"] or orders != baseline["batch_sha256"]:
                raise RuntimeError("Unmatched initialization or batch order")
        frozen, error = reload_checked(checkpoint, reference, x[~mask])
        config["max_logit_error"] = error
        save(out / f"{name}_config.json", config)
        results[coefficient] = dict(
            config=config, model=frozen, checkpoint=str(checkpoint), best_val_macro_f1=best
        )
    return results


def reload_checked(checkpoint, reference, x):
    import torch

    model = train._build_style_encoder("cpu")
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval().requires_grad_(False)
    expected = np.load(reference, allow_pickle=False)
    actual = model(torch.from_numpy(x))[1].numpy()
    if (
        actual.shape != expected.shape
        or not np.isfinite(actual).all()
        or not np.allclose(actual, expected, rtol=0, atol=1e-5)
    ):
        raise ValueError("Validation logits differ")
    return model, float(abs(actual - expected).max())
