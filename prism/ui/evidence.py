"""Accessible HTML views over the authoritative normalized alignment."""

from base64 import b64encode
from html import escape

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


def comparison(take):
    scores = take.evaluations()
    cards = "".join(card(k, scores[k]) for k in IDS)
    baseline = "confirmed reference" if take.provenance == "confirmed" else "source ASR"
    legend = ""
    if any(r["mode"] != "unavailable" for r in scores.values()):
        legend = f"<small>Normalized words · {baseline} → recognition · → substitution · − deletion · + insertion</small>"
    warning = take.comparison_warning() or ""
    return f'<div class="scores" aria-live="polite">{cards}</div>{legend}{warning}'


def link(filename, data):
    payload = b64encode(data).decode("ascii")
    return f'<a class="zip-link" download="{escape(filename)}" href="data:application/zip;base64,{payload}">Download ZIP</a>'
