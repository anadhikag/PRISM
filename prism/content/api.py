"""Member 1 • content interfaces."""

import contracts as ct


def transcribe(x: ct.Waveform) -> ct.Transcript:
    """Transcribe English speech."""
    ct.validate_audio(x)

    raise NotImplementedError(
        "prism.content.transcribe pending • Member 1 • Transcribe English speech"
    )
