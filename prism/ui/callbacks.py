"""Session-local source selection and analysis callbacks."""

import json
import logging
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from threading import Lock
from uuid import uuid4

import gradio as gr
from gradio.processing_utils import save_bytes_to_cache
from gradio.utils import get_upload_folder

import config
from pipeline import Modules, ProcessingWarning, Settings, Variant, analyse, generate
from prism.content import api, report
from prism.content.audio import load_wav
from prism.content.scoring import normalize
from prism.content.session import ContentSession
from prism.ui import evidence
from prism.voice import emotion_bundle, fetch

DEFAULTS = (Settings(room="bedroom"), Settings(room="cathedral"))
READY = "Upload a WAV or use an available microphone."
PENDING = "Ready to analyse."


def reset(index):
    s = DEFAULTS[index]
    return s.room, s.noise, s.snr_db, s.semitones


def select_source(path):
    # Give the comparison player its own media URL. Concurrent range requests
    # to the upload URL can interrupt the input waveform on repeated uploads.
    preview = Path(path).read_bytes() if path else None
    return preview, "", PENDING if path else READY, None, None


def unavailable(path):
    return "Editing unavailable. Analyse a voiced recording first."


@dataclass
class Take(ContentSession):
    path: str | None = None


# Synchronize only short state transitions. Decoding and inference run outside.
_guard = Lock()
CONTENT = Modules()


def playback(samples, name):
    # Use the same content-addressed cache as gr.Audio, with distinct download names.
    return save_bytes_to_cache(
        report.wav_bytes(samples), f"prism-{name}.wav", get_upload_folder()
    )


def change_source(path, take):
    with _guard:
        take.replace()
        take.path = None
        token = take.run_id
    if not path:
        return *select_source(None), ""
    try:
        samples = load_wav(path)
        preview = (playback(samples, "source"), "", PENDING, None, None)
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


def analyse_take(identity, take, reference, modules=CONTENT):
    with _guard:
        # Browser requests carry the run ID. Direct module callers may pass their WAV path.
        if take.source is None or not identity or identity not in (take.run_id, take.path):
            return (gr.skip(),) * 3
        if take.pending:
            return (gr.skip(),) * 3
        token, source = take.run_id, take.source
        take.pending = True
        take.invalidate()
    try:
        result = analyse(source, modules, isolate=True)
    except Exception:
        with _guard:
            if take.run_id == token:
                take.pending = False
        raise
    with _guard:
        if take.run_id != token:
            return (gr.skip(),) * 3
        take.pending = False
        identify(take, "source", result, modules)
        take.comparisons.clear()
        take.invalidate()
        take.analysis = result
        if result.transcribe is None:
            return "", gr.skip(), "ASR unavailable. Check prism.content.fetch and local models."
        text = result.transcribe["text"]
        draft = gr.skip()
        if take.provenance == "none":
            take.draft = reference or text
            take.provenance = "edited" if reference else "asr"
            if not reference:
                draft = text
        return (
            text,
            draft,
            (
                "Some measurements are unavailable."
                if result.warnings
                else "Analysis complete."
                if text
                else "No speech recognized."
            ),
        )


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
        gr.update(interactive=valid and not take.pending and not take.jobs),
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
        discard(take, key)
        return None, *view(take)


def download(take, token, text):
    with _guard:
        if (
            token != take.run_id
            or take.source is None
            or take.pending
            or take.jobs
            or text != take.draft
        ):
            return ""
        # Arrays and completed measurements are replaced, never mutated in place.
        version = take.version
        snapshot = replace(
            take,
            variants=take.variants.copy(),
            comparisons=take.comparisons.copy(),
            jobs={},
            models=take.models.copy(),
            timings=take.timings.copy(),
        )
    link = evidence.link(*report.build_zip(snapshot))
    with _guard:
        return link if take.run_id == token and take.version == version else ""


def identify(take, key, result, modules):
    meta = {}
    if result.transcribe and modules.transcribe is api.transcribe:
        meta = api.metadata()
    models = {}
    if result.speaker and modules.speaker is CONTENT.speaker:
        models["speaker"] = dict(
            model=fetch.MODEL, revision=fetch.REVISION, sha256=fetch.SHA256
        )
    if result.style and modules.style is CONTENT.style:
        models["style"] = dict(
            prosody="WORLD",
            emotion=emotion_bundle.metadata()["checkpoint"]
            if result.style["emotion"]
            else None,
            provenance=emotion_bundle.metadata() if result.style["emotion"] else None,
        )
    if result.estimate and modules.estimate is CONTENT.estimate:
        models["room"] = dict(model="room_rf.joblib", sha256=room_hash())
    take.models[key] = dict(meta, analyzers=models)
    take.timings[key] = sum(result.stages.values())


@cache
def room_hash():
    return json.loads((config.model_cache("acoustics") / "model/model.json").read_text())[
        "sha256"
    ]


def start_analysis(take, token):
    with _guard:
        if token != take.run_id or take.source is None or take.pending:
            return "", READY if take.source is None else gr.skip(), gr.skip()
        take.invalidate()
        return token, "Analysing speech…", ""


def begin(take, token, *values):
    with _guard:
        if token != take.run_id or take.source is None or not take.analysis or take.pending:
            return "", "Analyse the source first.", gr.skip(), gr.skip(), *view(take)
        ticket = uuid4().hex
        for key, i in (("A", 0), ("B", 4)):
            settings = Settings(*values[i : i + 4])
            discard(take, key)
            take.jobs[key] = (token, ticket, settings)
        return ticket, "Generating variants…", None, None, *view(take)


def finish(take, ticket, modules=CONTENT):
    for key in "AB":
        with _guard:
            job = take.jobs.get(key)
            if not job or job[1] != ticket:
                continue
            run, _, settings = job
            source = take.source
            pitch = (take.analysis.style or {}).get("f0_hz")
        if settings.semitones and not pitch:
            variant = Variant(
                settings, warnings=[ProcessingWarning("modify", "Pitch unavailable")]
            )
        else:
            try:
                variant = generate(source, settings, modules, controlled=True)
            except Exception as error:
                logging.getLogger(__name__).error(
                    "Variant %s failed (%s)", key, type(error).__name__
                )
                variant = Variant(
                    settings, warnings=[ProcessingWarning("generation", "Edit failed")]
                )
        with _guard:
            if take.jobs.get(key) != job:
                continue
            if take.publish(run, key, variant) and variant.measured:
                identify(take, key, variant.measured, modules)
    with _guard:
        outputs = []
        for key in "AB":
            job = take.jobs.get(key)
            if not job or job[1] != ticket:
                outputs.append(gr.skip())
                continue
            del take.jobs[key]
            audio = take.recording(key)[0]
            outputs.append(
                playback(audio, f"variant-{key.lower()}") if audio is not None else None
            )
        if all(isinstance(o, dict) for o in outputs):
            return (gr.skip(),) * 9
        warnings = [
            f"{k} · {', '.join(report.stage_warnings(take, k))}"
            for k in "AB"
            if report.stage_warnings(take, k)
        ]
        count = sum(take.recording(k)[0] is not None for k in "AB")
        message = (
            "Variants ready."
            if count == 2
            else "Partial results. Check settings and regenerate."
        )
        return *outputs, " ".join([message, *warnings]), *view(take)


def discard(take, key):
    take.jobs.pop(key, None)
    take.variants.pop(key, None)
    take.models.pop(key, None)
    take.timings.pop(key, None)
    take.comparisons.clear()
    take.invalidate()


def factors(take):
    with _guard:
        return evidence.factors(take.analysis)
