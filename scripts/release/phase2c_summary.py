"""Summarize committed Phase 2C measurement schemas without access to audio."""

import csv
import json
from pathlib import Path
from statistics import mean

from prism.acoustics.controlled import table

OUT = Path("reports/release/phase2c")


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf8"))


def voice():
    rows = []
    deltas = []
    for protocol in ("native", "transfer"):
        data = read(protocol + ".json")
        for r in data["records"]:
            row = {k: v for k, v in r.items() if not isinstance(v, (dict, list))}
            rows.append(dict(protocol=protocol, **row))
        for d in data["changes"]:
            deltas.append(
                dict(
                    protocol=protocol, **{k: v for k, v in d.items() if not isinstance(v, list)}
                )
            )
    table(OUT / "voice_scores.csv", rows)
    table(OUT / "paired_changes.csv", deltas)
    for a, b in zip(rows[:6], rows[6:], strict=True):
        if a["dry_f1"] != b["dry_f1"]:
            raise ValueError("Mismatched dry controls")
    return rows


def speech():
    data = read("speech.json")
    table(OUT / "content.csv", [dict(room=k, **v) for k, v in data["content"].items()])
    conditions = []
    for cond, pair in data["classifiers"].items():
        a, b = pair["original"], pair["corrected"]
        conditions.append(
            dict(
                condition=cond,
                original_accuracy=a["accuracy"],
                corrected_accuracy=b["accuracy"],
                original_f1=a["macro_f1"],
                corrected_f1=b["macro_f1"],
                delta_f1=b["macro_f1"] - a["macro_f1"],
                original_errors=a["errors"],
                corrected_errors=b["errors"],
            )
        )
    table(OUT / "conditions.csv", conditions)
    with (OUT / "../../acoustics/controlled_v2/scores.csv").open() as stream:
        old = list(csv.DictReader(stream))
    for col in ("original_f1", "corrected_f1"):
        print(
            col,
            "validation",
            mean(float(r[col]) for r in old),
            "reserved",
            mean(r[col] for r in conditions[1:]),
        )
    return data


def plots(data):
    from PIL import Image, ImageDraw, ImageFont

    ink = "#162d47"
    blue = "#2266a4"
    green = "#007869"
    rust = "#bd4a19"

    def panel(name, title, sub, head, rows):
        scale = 2
        im = Image.new("RGB", (scale * 1050, scale * (202 + len(rows) * 53)), "white")
        draw = ImageDraw.Draw(im)

        def text(x, y, value, size=18, bold=False, color=ink):
            font = ImageFont.truetype("arialbd.ttf" if bold else "arial.ttf", size * scale)
            draw.text((scale * x, scale * y), value, font=font, fill=color, anchor="lm")

        text(32, 38, title, 28, True)
        text(32, 81, sub, 18)
        for x, column in zip([32, 290, 475, 660, 840], head, strict=True):
            text(x, 132, column, 17, True)
        for i, (label, *scores) in enumerate(rows):
            y = 180 + i * 53
            text(32, y, label, 18, True)
            for j, (value, col) in enumerate(
                zip(scores, [blue, green, rust, ink], strict=True)
            ):
                x = 290 + j * 185
                text(x, y - 6, f"{value:.4f}", 18, True, col)
                draw.line(
                    (x * scale, (y + 11) * scale, (x + 148) * scale, (y + 11) * scale),
                    "#e4eaf0",
                    5 * scale,
                )
                draw.line(
                    (x * scale, (y + 11) * scale, (x + 148 * value) * scale, (y + 11) * scale),
                    col,
                    5 * scale,
                )
        im.save(OUT / name)

    rows = []
    for key in ("native", "transfer"):
        agg = read(key + ".json")["aggregate"]
        for method in ("baseline", "paired"):
            rows.append(
                (
                    key.title() + " / " + method,
                    *[
                        agg[method][k]["mean"]
                        for k in ("dry_f1", "wet_f1", "logistic", "forest")
                    ],
                )
            )
    panel(
        "voice.png",
        "Does paired learning hide the recording condition?",
        "Mean over three seeds on actors 21–24. Higher emotion F1 is better. Probe chance is 0.50. Bars span 0–1.",
        ["Renderer / loss", "Dry F1", "Wet F1", "Logistic BA", "Forest BA"],
        rows,
    )
    rows = []
    for cond, pair in data["classifiers"].items():
        a, b = pair["original"], pair["corrected"]
        rows.append(
            (
                cond.title() + (" dB" if " " in cond else ""),
                a["accuracy"],
                b["accuracy"],
                a["macro_f1"],
                b["macro_f1"],
            )
        )
    panel(
        "rooms.png",
        "Room classification on the eight reserved speakers",
        "160 views per row. Primary uses production presets. The quiet and noisy grid uses varied RIRs. Bars span 0–1.",
        ["Condition", "Original acc.", "Candidate acc.", "Original F1", "Candidate F1"],
        rows,
    )


if __name__ == "__main__":
    voice()
    plots(speech())
