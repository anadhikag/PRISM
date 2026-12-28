"""English transcription using a single process-local CPU model."""

from threading import Lock

import contracts as ct
from prism.content import fetch

CPU_THREADS = 2
NUM_WORKERS = 1
_model = None
_name = None
_lock = Lock()
OPTIONS = dict(
    language="en",
    beam_size=1,
    temperature=0.0,
    vad_filter=False,
    condition_on_previous_text=False,
)


def verified_model():
    return fetch.verified_model(fetch.selected_model())


def metadata():
    name = _name or fetch.selected_model()
    repo, revision, _ = fetch.specification(name)
    return dict(
        model=name,
        repository=repo,
        revision=revision,
        device="cpu",
        compute_type="int8",
        cpu_threads=CPU_THREADS,
        num_workers=NUM_WORKERS,
        **OPTIONS,
    )


def get_model():
    global _model, _name
    with _lock:
        selected = fetch.selected_model()
        if _model is None:
            _model = load_model(verified_model())
            _name = selected
        elif _name != selected:
            raise ValueError("Restart PRISM to change PRISM_ASR_MODEL")
        return _model


def load_model(path):
    from faster_whisper import WhisperModel

    return WhisperModel(
        str(path),
        device="cpu",
        compute_type="int8",
        cpu_threads=CPU_THREADS,
        num_workers=NUM_WORKERS,
        local_files_only=True,
    )


def transcribe(x: ct.Waveform) -> ct.Transcript:
    """Return the unedited decoding, including an empty string for no segments."""
    ct.validate_audio(x)
    return {"text": decode(get_model(), x)}


def decode(model, x: ct.Waveform) -> str:
    segments, _ = model.transcribe(x, **OPTIONS)
    words = (segment.text.strip() for segment in segments)
    return " ".join(filter(None, words))
