"""Member 2 • voice interfaces."""

import contracts as ct


def speaker(x: ct.Waveform) -> ct.Speaker:
    """Extract a unit speaker embedding."""
    ct.validate_audio(x)

    raise NotImplementedError(
        "prism.voice.speaker pending • Member 2 • Extract a unit speaker embedding"
    )


def style(x: ct.Waveform) -> ct.Style:
    """Measure prosody and optional emotion."""
    ct.validate_audio(x)

    raise NotImplementedError(
        "prism.voice.style pending • Member 2 • Measure prosody and optional emotion"
    )


def modify(x: ct.Waveform, *, semitones: float = 0.0) -> ct.Waveform:
    """Shift voiced pitch in semitones."""
    ct.validate_audio(x)
    ct.validate_pitch(semitones)
    raise NotImplementedError(
        "prism.voice.modify pending • Member 2 • Shift voiced pitch in semitones"
    )
