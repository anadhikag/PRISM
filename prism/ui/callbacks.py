"""Phase 0 handles file selection only. M1 will connect WAV ingestion here."""

from pathlib import Path

from pipeline import Settings

DEFAULTS = (Settings(room="bedroom"), Settings(room="cathedral"))
READY = "Choose a WAV or record a take to start."
PENDING = "Analysis and editing are unavailable in Phase 0. You can listen and adjust settings."


def reset(index):
    s = DEFAULTS[index]
    return s.room, s.noise, s.snr_db, s.semitones


def select_source(path):
    # Give the comparison player its own media URL. Concurrent range requests
    # to the upload URL can interrupt the input waveform on repeated uploads.
    preview = Path(path).read_bytes() if path else None
    return preview, "", PENDING if path else READY, None, None


def unavailable(path):
    return PENDING if path else READY + " Analysis and editing are pending."
