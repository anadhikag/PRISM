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
        "pitch_drift": "Pitch drift (st)",
        "room": "Estimated room",
        "f0_hz": "Pitch (Hz)",
        "rms_dbfs": "Energy (dBFS)",
        "duration_s": "Analysed (s)",
        "playback_s": "Playback (s)",
        "emotion": "Emotion · experimental",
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
        content = "".join(
            f"<td>{'—' if v is None else escape(str(round(v, 3) if isinstance(v, float) else v))}</td>"
            for v in cells
        )
        rows.append(f'<tr><th scope="row">{label}</th>{content}</tr>')
    return f'<table class="metrics"><thead><tr><th>Measurement</th>{headings}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


def comparison(take):
    scores = take.evaluations()
    cards = "".join(card(k, scores[k]) for k in IDS)
    baseline = "confirmed reference" if take.provenance == "confirmed" else "source ASR"
    legend = ""
    if any(r["mode"] != "unavailable" for r in scores.values()):
        legend = f"<small>Normalized words · {baseline} → recognition · → substitution · − deletion · + insertion</small>"
    mode = take.mode()
    names = {"semitones": "pitch", "snr_db": "SNR"}
    factors = ", ".join(names.get(k, k) for k in mode["factors"])
    heading = {
        "controlled": f"Controlled {factors} comparison",
        "exploratory": f"Exploratory · {factors}",
        "identical": "Identical effective settings",
        "incomplete": "",
    }[mode["mode"]]
    warning = take.comparison_warning() or ""
    missing = "".join(
        f"<small>{key} · {', '.join(messages)}</small>"
        for key in IDS
        if (messages := report.stage_warnings(take, key))
    )
    return f'<div class="mode">{heading}</div><div class="scores" aria-live="polite">{cards}</div>{legend}<div>{warning}</div>{missing}{metrics(take)}'


def link(filename, data):
    payload = b64encode(data).decode("ascii")
    return f'<a class="zip-link" download="{escape(filename)}" href="data:application/zip;base64,{payload}">Download ZIP</a>'


def contour(track):
    voiced = [v for v in track if v is not None]
    if not voiced:
        return '<div class="contour">Source pitch unavailable</div>'
    low = max(0, int(min(voiced)) - 5)
    high = int(max(voiced)) + 6
    end = (len(track) - 1) * 0.01
    path = []
    pen = "M"
    for i, hz in enumerate(track):
        if hz is None:
            pen = "M"
            continue
        x = 36 + 210 * i / max(1, len(track) - 1)
        y = 15 + 79 * (high - hz) / (high - low)
        path.append(f"{pen}{x:.2f} {y:.2f}" + ("h0" if pen == "M" else ""))
        pen = "L"
    return f"""<div class="contour">Source pitch · Hz
    <svg viewBox="0 0 254 120" role="img" aria-label="Source pitch in Hz over time in seconds">
    <path d="M36 15H246M36 94H246" stroke="#50627c"/>
    <g fill="#c3d1e2" font-size="12"><text x="0" y="19">{high}</text>
    <text x="0" y="98">{low}</text><text x="36" y="114">0 s</text>
    <text text-anchor="end" x="246" y="114">{end:.2f} s</text></g>
    <path stroke="#c6a2ff" fill="none" stroke-linecap="round" stroke-width="2" d="{" ".join(path)}"/>
    </svg></div>"""


def factors(result):
    from prism.ui.components import glyph

    def panel(name, color, body):
        return f'<div class="factor" style="--tone:{color}"><h3>{glyph(name)}{name}</h3>{body}</div>'

    def rows(items):
        return (
            "<dl>" + "".join(f"<div><dt>{k}</dt><dd>{v}</dd></div>" for k, v in items) + "</dl>"
        )

    empty = "Unavailable" if result else "—"
    speaker = "Voice reference captured" if result and result.speaker else empty
    style = result.style if result else None
    room = (result.estimate or {}).get("room") if result else None
    details = rows(
        [
            ("Median pitch", f"{style['f0_hz']:.1f} Hz" if style and style["f0_hz"] else empty),
            ("Energy", f"{style['rms_dbfs']:.1f} dBFS" if style else empty),
            ("Analysed", f"{style['duration_s']:.3f} s" if style else empty),
            (
                "Emotion · experimental",
                style["emotion"] if style and style["emotion"] else empty,
            ),
        ]
    )
    if style:
        if style["emotion"]:
            details += (
                "<small>Trained on acted speech. May be unreliable on natural recordings. "
                "Does not establish how the speaker feels.</small>"
            )
        details += contour(style["pitch_track"])
    return (
        panel(
            "Speaker",
            "#90bfff",
            f"<p>{speaker}</p><small>Similarity does not verify identity.</small>",
        ),
        panel("Style", "#c6a2ff", details),
        panel(
            "Background",
            "#ffbd81",
            rows([("Estimated room", room.title() if room else empty)])
            + "<small>Room class learned from simulated rooms. Scene, SNR and RT60 unavailable.</small>",
        ),
    )
