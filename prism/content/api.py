"""English transcription using a single process-local CPU model."""

from threading import Lock

import contracts as ct
from prism.content.fetch import verified_model

CPU_THREADS = 2
NUM_WORKERS = 1
_model = None
_lock = Lock()


def get_model():
    global _model
    with _lock:
        if _model is None:
            path = verified_model()
            from faster_whisper import WhisperModel

            _model = WhisperModel(
                str(path),
                device="cpu",
                compute_type="int8",
                cpu_threads=CPU_THREADS,
                num_workers=NUM_WORKERS,
                local_files_only=True,
            )
        return _model


def transcribe(x: ct.Waveform) -> ct.Transcript:
    """Return the unedited decoding, including an empty string for no segments."""
    ct.validate_audio(x)
    segments, _ = get_model().transcribe(
        x,
        language="en",
        beam_size=1,
        temperature=0.0,
        vad_filter=False,
        condition_on_previous_text=False,
    )
    words = (segment.text.strip() for segment in segments)
    return {"text": " ".join(filter(None, words))}
