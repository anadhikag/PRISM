"""Accessible HTML views over the authoritative normalized alignment."""

from base64 import b64encode
from html import escape

from prism.content import report
from prism.content.session import IDS


def alignment(ops):
    parts = []
    for op in ops:
        ref = " ".join(map(escape, op["reference_tokens"]))
        hyp = " ".join(map(escape, op["hypothesis_tokens"]))
        parts.append(
            {
                "equal": ref,
                "substitute": f"<mark>{ref} → {hyp}</mark>",
                "delete": f"<del>− {ref}</del>",
                "insert": f"<ins>+ {hyp}</ins>",
            }[op["type"]]
        )
    return " ".join(parts)


def card(key, r):
    label = "Source" if key == "source" else f"Variant {key}"
    if r["mode"] == "unavailable":
        detail = "Unavailable"
        if key == "source" and r["hypothesis"] is not None:
            detail = "Confirm the reference to see WER."
    else:
        wer = r["wer"]
        if wer is not None:
            detail = f"<strong>WER {wer:.2%}</strong>"
            if r["number_wer"] != wer:
                detail += f"<br>Number-normalized WER {r['number_wer']:.2%}"
        else:
            ratio = r["disagreement"]
            detail = "ASR disagreement " + (
                f"{ratio:.2%}" if ratio is not None else "unavailable"
            )
        detail += (
            f"<small>{r['hits']} correct / {r['baseline_words']} words · "
            f"{r['substitutions']} substituted · {r['deletions']} deleted · "
            f"{r['insertions']} inserted</small><p>{alignment(r['alignment'])}</p>"
        )
    if key != "source" and r["hypothesis"] is not None:
        detail += f"<details><summary>Raw ASR</summary>{escape(r['hypothesis'])}</details>"
    return f"<section><h4>{label}</h4>{detail}</section>"


def metrics(take):
    values = {key: report.measurements(take, key) for key in IDS}
    labels = {
        "cosine": "Speaker cosine similarity",
        "pitch_drift": "Pitch drift",
        "room": "Estimated room",
        "f0_hz": "Pitch (Hz)",
        "rms_dbfs": "Energy (dBFS)",
        "duration_s": "Duration (s)",
        "emotion": "Emotion",
        "scene": "Scene",
        "snr_db": "SNR (dB)",
        "rt60_s": "RT60 (s)",
    }
    keys = IDS if any(v is not None for v in values["source"].values()) else IDS[1:]
    headings = "".join(
        f"<th>{'Source' if k == 'source' else 'Variant ' + k}</th>" for k in keys
    )
    rows = []
    for field, label in labels.items():
        cells = [values[k][field] for k in keys]
        if field not in ("cosine", "pitch_drift", "room") and all(v is None for v in cells):
            continue
        content = "".join(f"<td>{'—' if v is None else escape(str(v))}</td>" for v in cells)
        rows.append(f'<tr><th scope="row">{label}</th>{content}</tr>')
    return f'<table class="metrics"><thead><tr><th>Measurement</th>{headings}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


def comparison(take):
    scores = take.evaluations()
    cards = "".join(card(k, scores[k]) for k in IDS)
    baseline = "confirmed reference" if take.provenance == "confirmed" else "source ASR"
    legend = ""
    if any(r["mode"] != "unavailable" for r in scores.values()):
        legend = f"<small>Normalized words · {baseline} → recognition · → substitution · − deletion · + insertion</small>"
    warning = take.comparison_warning() or ""
    missing = "".join(
        f"<small>{key} · {', '.join(messages)}</small>"
        for key in IDS
        if (messages := report.stage_warnings(take, key))
    )
    return f'<div class="scores" aria-live="polite">{cards}</div>{legend}{warning}{missing}{metrics(take)}'


def link(filename, data):
    payload = b64encode(data).decode("ascii")
    return f'<a class="zip-link" download="{escape(filename)}" href="data:application/zip;base64,{payload}">Download ZIP</a>'
