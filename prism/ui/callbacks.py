"""Session-local source selection and analysis callbacks."""

from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import gradio as gr

from pipeline import Modules, Session, Settings, analyse
from prism.content.audio import load_wav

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
    return "Editing is unavailable in Phase 1A."


@dataclass
class Take(Session):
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
        token, source = take.run_id, take.source
    result = analyse(source, modules)
    with _guard:
        if take.run_id != token:
            return (gr.skip(),) * 3
        first = take.analysis is None or take.analysis.transcribe is None
        take.analysis = result
        if result.transcribe is None:
            warning = next(w.message for w in result.warnings if w.stage == "transcribe")
            return "", gr.skip(), warning
        text = result.transcribe["text"]
        draft = text if first and not reference else gr.skip()
        return text, draft, "Review the draft reference." if text else "No speech recognized."
