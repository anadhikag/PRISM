"""Session-local source selection and analysis callbacks."""

from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from time import perf_counter

import gradio as gr

from pipeline import Modules, Settings, analyse
from prism.content import api, report
from prism.content.audio import load_wav
from prism.content.scoring import normalize
from prism.content.session import ContentSession
from prism.ui import evidence

DEFAULTS = (Settings(room="bedroom"), Settings(room="cathedral"))
READY = "Choose a WAV or record a take to start."
PENDING = "Ready to analyse. Voice, background and editing are unavailable."


def reset(index):
    s = DEFAULTS[index]
    return s.room, s.noise, s.snr_db, s.semitones


def select_source(path):
    # Give the comparison player its own media URL. Concurrent range requests
    # to the upload URL can interrupt the input waveform on repeated uploads.
    preview = Path(path).read_bytes() if path else None
    return preview, "", PENDING if path else READY, None, None


def unavailable(path):
    return "Voice and acoustic editing are unavailable."


@dataclass
class Take(ContentSession):
    path: str | None = None


# Synchronize only short state transitions. Decoding and inference run outside.
_guard = Lock()
CONTENT = Modules(speaker=None, style=None, estimate=None, modify=None, render=None)


def change_source(path, take):
    with _guard:
        take.replace()
        take.path = None
        token = take.run_id
    if not path:
        return *select_source(None), ""
    try:
        samples = load_wav(path)
        preview = select_source(path)
    except ValueError as exc:
        with _guard:
            if take.run_id != token:
                return (gr.skip(),) * 6
            return None, "", str(exc), None, None, ""
    with _guard:
        if take.run_id != token:
            return (gr.skip(),) * 6
        take.replace(samples)
        take.path = path
        return *preview, ""


def analyse_take(path, take, reference, modules=CONTENT):
    with _guard:
        if take.source is None or path != take.path:
            return gr.skip(), gr.skip(), gr.skip() if path else READY
        if take.pending:
            return (gr.skip(),) * 3
        token, source = take.run_id, take.source
        take.pending = True
        take.invalidate()
    start = perf_counter()
    try:
        result = analyse(source, modules)
    except Exception:
        with _guard:
            if take.run_id == token:
                take.pending = False
        raise
    with _guard:
        if take.run_id != token:
            return (gr.skip(),) * 3
        take.pending = False
        take.timings["source"] = perf_counter() - start
        take.models.pop("source", None)
        if result.transcribe is not None and modules.transcribe is api.transcribe:
            take.models["source"] = api.metadata()
        take.comparisons.clear()
        take.invalidate()
        take.analysis = result
        if result.transcribe is None:
            warning = next(w.message for w in result.warnings if w.stage == "transcribe")
            return "", gr.skip(), warning
        text = result.transcribe["text"]
        draft = gr.skip()
        if take.provenance == "none":
            take.draft = reference or text
            take.provenance = "edited" if reference else "asr"
            if not reference:
                draft = text
        return text, draft, "Analysis complete." if text else "No speech recognized."


def view(take, message=None):
    label = {
        "confirmed": "Reference confirmed",
        "edited": "Reference edited — confirm again",
    }.get(take.provenance, "Unverified reference")
    valid = take.source is not None
    count = sum(take.recording(k)[0] is not None for k in ("A", "B"))
    scope = ["Source only", "Partial run", "Complete run"][count] if valid else "No source"
    return (
        message or label,
        evidence.comparison(take),
        gr.update(interactive=valid and bool(normalize(take.draft))),
        gr.update(interactive=valid and not take.pending),
        scope,
        "",
    )


def refresh(take):
    with _guard:
        return view(take)


def load_source(path, take):
    values = change_source(path, take)
    with _guard:
        if take.path != path and take.source is not None:
            return (gr.skip(),) * 13
        return *values, take.run_id, *view(take)


def edit(take, token, text, confirm=False):
    with _guard:
        try:
            if not take.update_reference(token, text, confirm=confirm):
                return (gr.skip(),) * 6
        except ValueError as exc:
            return view(take, str(exc))
        return view(take)


def confirm_reference(take, token, text):
    return edit(take, token, text, True)


def settings_changed(take, token, key):
    with _guard:
        if token != take.run_id:
            return (gr.skip(),) * 7
        take.variants.pop(key, None)
        take.models.pop(key, None)
        take.timings.pop(key, None)
        take.comparisons.clear()
        take.invalidate()
        return None, *view(take)


def download(take, token, text):
    with _guard:
        if token != take.run_id or take.source is None or take.pending or text != take.draft:
            return ""
        return evidence.link(*report.build_zip(take))
