"""Portable evidence. All scoring rates are fractions, times are seconds."""

import json
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
from uuid import uuid4
from zipfile import ZipFile

import soundfile as sf

import config
import contracts
from prism.content.scoring import NUMBER_POLICY, POLICY
from prism.content.session import IDS, ContentSession


def wav_bytes(x):
    contracts.validate_audio(x)
    buf = BytesIO()
    sf.write(buf, x, config.SAMPLE_RATE, format="WAV", subtype="FLOAT")
    buf.seek(0)
    decoded, rate = sf.read(buf, dtype="float32")
    if rate != config.SAMPLE_RATE or decoded.tobytes() != x.tobytes():
        raise ValueError("WAV verification failed")
    return buf.getvalue()


def fields(obj, keys):
    return {k: (obj or {}).get(k) for k in keys.split()}


def measurements(session, key):
    x, analysis = session.recording(key)
    measured = fields(analysis.style if analysis else None, "f0_hz rms_dbfs duration_s emotion")
    measured.update(fields(analysis.estimate if analysis else None, "room scene snr_db rt60_s"))
    comparison = session.comparisons.get(key) if x is not None else None
    measured.update(fields(vars(comparison) if comparison else None, "cosine pitch_drift"))
    return measured


def stage_warnings(session, key):
    _, analysis = session.recording(key)
    warnings = []
    for stage in (session.variants.get(key), analysis):
        if stage:
            for w in stage.warnings:
                if w.stage in (
                    "transcribe",
                    "speaker",
                    "style",
                    "estimate",
                    "modify",
                    "render",
                ):
                    warnings.append(f"{w.stage} unavailable")
    return warnings


def clip_record(session, key, evaluation, archive):
    x, analysis = session.recording(key)
    variant = session.variants.get(key)
    requested = (
        fields(vars(variant.requested), "semitones room noise snr_db seed") if variant else None
    )
    filename = digest = samples = duration = None
    if x is not None:
        data = wav_bytes(x)
        filename = key + ".wav"
        archive.writestr(filename, data)
        digest = sha256(data).hexdigest()
        samples = len(x)
        duration = samples / config.SAMPLE_RATE
    model = session.models.get(key) if evaluation["hypothesis"] is not None else None
    return dict(
        clip_id=key,
        available=x is not None,
        filename=filename,
        sha256=digest,
        sample_count=samples,
        duration_s=duration,
        requested=requested,
        analysis_available=analysis is not None,
        analysis_s=session.timings.get(key) if analysis else None,
        asr_available=evaluation["hypothesis"] is not None,
        transcript=evaluation["hypothesis"],
        asr=fields(
            model,
            "model repository revision device compute_type cpu_threads num_workers language beam_size temperature vad_filter condition_on_previous_text",
        )
        if model
        else None,
        measured=measurements(session, key),
        warnings=stage_warnings(session, key),
        evaluation=evaluation,
    )


def build_zip(session: ContentSession):
    """Caller holds the session guard throughout serialization. No disk-backed exports."""
    if session.source is None or session.pending:
        raise ValueError("A stable source is required")
    evaluations = session.evaluations()
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        clips = {key: clip_record(session, key, evaluations[key], archive) for key in IDS}
        available = [key for key in IDS if clips[key]["available"]]
        missing = [key for key in IDS if key not in available]
        warnings = [f"{k}: {msg}" for k in IDS for msg in clips[k]["warnings"]]
        if warning := session.comparison_warning():
            warnings.append(warning)
        report = dict(
            schema_version="1.0",
            run_id=session.run_id,
            created_utc=datetime.now(UTC).isoformat(),
            sample_rate=config.SAMPLE_RATE,
            completeness={1: "source-only", 2: "partial", 3: "complete"}[len(available)],
            available=available,
            missing=missing,
            warnings=warnings,
            clips=clips,
            reference=dict(
                text=session.draft,
                provenance=session.provenance,
                confirmed=session.provenance == "confirmed",
                policy=POLICY,
                number_policy=NUMBER_POLICY,
            ),
        )
        archive.writestr("report.json", json.dumps(report, allow_nan=False, indent=2))
    return f"PRISM_{uuid4().hex}.zip", buffer.getvalue()
