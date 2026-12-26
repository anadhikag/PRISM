"""Score the trained room classifier on the validation speakers at fixed SNRs.

Reads the manifest written by train.py and re-renders each validation take. Never opens test.
"""

import argparse
import csv
import json
from pathlib import Path

from prism.acoustics import assets, model, train

SNRS = (5, 10, 15, 20, 30)


def evaluate(data: Path, root: Path, report: dict | None = None, save=None) -> dict:
    """Score every condition. Conditions already in `report` are skipped, so a run can resume."""
    from sklearn.metrics import accuracy_score, confusion_matrix

    forest = model.load(root)
    with open(root / "model" / "manifest.csv", newline="", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["split"] == "val"]
    for row in rows:
        row["rir_seed"] = int(row["rir_seed"])
        if row["room"] != "dry":
            row["t_s"], row["late_gain"] = float(row["t_s"]), float(row["late_gain"])
    labels = list(model.LABELS.values())
    truth = [model.LABELS[r["room"]] for r in rows]
    report = dict(report or {})
    conditions = [("quiet", None)] + [(n, s) for n in assets.SCENES for s in SNRS]
    for scene, snr in conditions:
        name = scene if snr is None else f"{scene}@{snr}dB"
        if name in report:
            continue
        guess = []
        for row in rows:
            noisy = dict(row, noise_id="none" if snr is None else f"val/{scene}", snr_db=snr)
            guess.append(model.predict_room(forest, train.render_row(noisy, data, root)))
        report[name] = dict(
            accuracy=round(float(accuracy_score(truth, guess)), 3),
            macro_f1=round(train.macro_f1(truth, guess), 3),
            confusion=confusion_matrix(truth, guess, labels=labels).tolist(),
        )
        if save:
            save(dict(clips=len(rows), labels=labels, conditions=report))
    return dict(clips=len(rows), labels=labels, conditions=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=assets.cache() / "LibriSpeech/dev-clean")
    args = parser.parse_args()
    out = assets.cache() / "model" / "evaluation.json"
    digest = assets.sha256(model.paths(assets.cache())[0])
    done = json.loads(out.read_text("utf-8")) if out.is_file() else {}
    done = done["conditions"] if done.get("model_sha256") == digest else {}

    def save(report):
        out.write_text(
            json.dumps(report | {"model_sha256": digest}, indent=2), encoding="utf-8"
        )

    report = evaluate(args.data, assets.cache(), done, save)
    save(report)
    for name, result in report["conditions"].items():
        print(f"{name:16} accuracy {result['accuracy']:.3f}  macro-F1 {result['macro_f1']:.3f}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
