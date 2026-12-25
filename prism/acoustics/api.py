"""Member 3 • acoustics interfaces."""

import config
import contracts as ct
from prism.acoustics import assets, mix, model, rir


def estimate(x: ct.Waveform) -> ct.Estimate:
    """Estimate acoustic classes from samples alone.

    Only the room class is trained. Scene, SNR and RT60 stay null.
    Raises contracts.MissingWeights until a classifier has been trained.
    """
    ct.validate_audio(x)
    forest = model.load(assets.cache())
    return {
        "room": model.predict_room(forest, x),
        "scene": None,
        "snr_db": None,
        "rt60_s": None,
    }


def render(
    x: ct.Waveform,
    *,
    room: ct.Room = "dry",
    noise: ct.Noise = "none",
    snr_db: float = config.DEFAULT_SNR,
    seed: int = config.DEFAULT_SEED,
) -> ct.Waveform:
    """Apply a simulated room, then noise. Returns a new array including the wet tail.

    The tail adds L - 1 samples. Inputs whose output would exceed the 20 s analysis limit
    raise ValueError. Noise needs an imported recording, else contracts.MissingWeights.
    """
    ct.validate_audio(x)
    ct.validate_render(room, noise, snr_db, seed)
    if room == "dry" and noise == "none":
        return x.copy()
    h = rir.room_ir(room, seed)
    if x.size + h.size - 1 > config.PROCESSED_MAX_S * config.SAMPLE_RATE:
        raise ValueError("Rendered tail would exceed the processed audio limit")
    y = mix.convolve(x, h)
    if noise != "none":
        track, _ = assets.load_noise("render", noise, assets.cache())
        y = mix.add_noise(y, mix.segment(track, y.size, seed), snr_db, x.size)
    return mix.limit(y)
