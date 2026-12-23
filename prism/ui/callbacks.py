"""Phase 0 handles file selection only. M1 will connect WAV ingestion here."""

from pipeline import Settings

DEFAULTS = (Settings(room="bedroom"), Settings(room="cathedral"))
READY = "Choose a WAV or record a take to start."
PENDING = "Analysis and editing are unavailable in Phase 0. You can listen and adjust settings."


def reset(index):
    s = DEFAULTS[index]
    return s.room, s.noise, s.snr_db, s.semitones


def select_source(path):
    return path, "", PENDING if path else READY, None, None


def unavailable(path):
    return PENDING if path else READY + " Analysis and editing are pending."
