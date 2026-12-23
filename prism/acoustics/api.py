"""Member 3 • acoustics interfaces."""

import config
import contracts as ct


def estimate(x: ct.Waveform) -> ct.Estimate:
    """Estimate acoustic classes from samples alone."""
    ct.validate_audio(x)

    raise NotImplementedError(
        "prism.acoustics.estimate pending • Member 3 • Estimate acoustic classes from samples alone"
    )


def render(
    x: ct.Waveform,
    *,
    room: ct.Room = "dry",
    noise: ct.Noise = "none",
    snr_db: float = config.DEFAULT_SNR,
    seed: int = config.DEFAULT_SEED,
) -> ct.Waveform:
    """Apply room then noise."""
    ct.validate_audio(x)
    ct.validate_render(room, noise, snr_db, seed)
    raise NotImplementedError(
        "prism.acoustics.render pending • Member 3 • Apply room then noise"
    )
