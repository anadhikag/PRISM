"""Shared wire types and validation. No model or UI dependencies."""

import math
from typing import Literal, Protocol, TypeAlias, TypedDict, get_args

import numpy as np
from numpy.typing import NDArray

import config as c

Waveform: TypeAlias = NDArray[np.float32]
Room = Literal["dry", "bedroom", "hall", "cathedral"]
Noise = Literal["none", "traffic", "forest"]
RoomClass = Literal["dry", "short", "medium", "long"]
Scene = Literal["quiet", "traffic", "forest"]
Emotion = Literal["neutral", "happy", "sad", "angry"]
ROOMS = get_args(Room)
NOISES = get_args(Noise)


class Transcript(TypedDict):
    text: str


class Speaker(TypedDict):
    vector: NDArray[np.float32]


class Style(TypedDict):
    f0_hz: float | None
    rms_dbfs: float
    duration_s: float
    pitch_track: list[float | None]
    emotion: Emotion | None


class Estimate(TypedDict):
    room: RoomClass | None
    scene: Scene | None
    snr_db: float | None
    rt60_s: float | None


class Modifier(Protocol):
    def __call__(self, x: Waveform, *, semitones: float = 0.0) -> Waveform: ...


class Renderer(Protocol):
    def __call__(
        self,
        x: Waveform,
        *,
        room: Room = "dry",
        noise: Noise = "none",
        snr_db: float = c.DEFAULT_SNR,
        seed: int = c.DEFAULT_SEED,
    ) -> Waveform: ...


class MissingWeights(RuntimeError):
    """Expected local model files are unavailable."""


def validate_scalar(value: object) -> None:
    if value is None or type(value) in (bool, str, int):
        return
    if type(value) is not float or not math.isfinite(value):
        raise ValueError("Expected a finite native JSON scalar")


def _number(value, limits, label):
    if type(value) not in (float, int) or not limits[0] <= value <= limits[1]:
        raise ValueError(f"{label} must be in {limits}")


def _choice(value, choices):
    if type(value) is not str or value not in choices:
        raise ValueError(f"Expected one of {choices}")


def validate_pitch(semitones: float) -> None:
    _number(semitones, c.PITCH_RANGE, "Pitch")


def validate_render(room: Room, noise: Noise, snr_db: float, seed: int) -> None:
    _choice(room, ROOMS)
    _choice(noise, NOISES)
    _number(snr_db, c.SNR_RANGE, "SNR")
    if type(seed) is not int:
        raise ValueError("Seed must be an integer")


def validate_silence(x: Waveform) -> None:
    rms = np.sqrt(np.mean(np.square(x, dtype=np.float64)))
    if not rms >= 10 ** (c.MIN_RMS_DBFS / 20):
        raise ValueError(f"Recording below {c.MIN_RMS_DBFS} dBFS")


def validate_audio(
    x: Waveform, *, sample_rate: int = c.SAMPLE_RATE, source: bool = False
) -> None:
    if type(sample_rate) is not int or sample_rate != c.SAMPLE_RATE:
        raise ValueError(f"Expected {c.SAMPLE_RATE} Hz")
    if (
        not isinstance(x, np.ndarray)
        or x.dtype != np.float32
        or x.ndim != 1
        or not x.flags.c_contiguous
    ):
        raise ValueError("Expected contiguous mono float32 samples")
    minimum, maximum = (
        (c.SOURCE_MIN_S * c.SAMPLE_RATE, c.SOURCE_MAX_S) if source else (1, c.PROCESSED_MAX_S)
    )
    if not minimum <= x.size <= maximum * c.SAMPLE_RATE:
        raise ValueError("Audio duration outside allowed range")
    if not np.isfinite(x).all() or np.abs(x).max() > 1:
        raise ValueError("Expected finite audio within [-1, 1]")
    if source:
        validate_silence(x)


def validate_vector(v: Waveform) -> None:
    if (
        not isinstance(v, np.ndarray)
        or v.dtype != np.float32
        or v.shape != (c.VECTOR_SIZE,)
        or not abs(np.linalg.norm(v.astype(float)) - 1) <= c.NORM_TOL
    ):
        raise ValueError(f"Expected unit float32 vector of length {c.VECTOR_SIZE}")


def _float(value, *, nullable=True, positive=False):
    if nullable and value is None:
        return
    if type(value) is not float or not math.isfinite(value) or (positive and value <= 0):
        raise ValueError("Invalid measurement")


def validate_result(kind: str, result: dict) -> None:
    schema = {
        "transcribe": Transcript,
        "speaker": Speaker,
        "style": Style,
        "estimate": Estimate,
    }.get(kind)
    if (
        schema is None
        or not isinstance(result, dict)
        or result.keys() != schema.__required_keys__
    ):
        raise ValueError(f"Unexpected {kind} fields")
    if kind == "transcribe":
        if type(result["text"]) is not str:
            raise ValueError("Expected transcript string")
    elif kind == "speaker":
        validate_vector(result["vector"])
    elif kind == "style":
        _float(result["f0_hz"], positive=True)
        _float(result["duration_s"], nullable=False, positive=True)
        _float(result["rms_dbfs"], nullable=False)
        if result["emotion"] is not None:
            _choice(result["emotion"], get_args(Emotion))
        track = result["pitch_track"]
        if (
            not isinstance(track, list)
            or abs(len(track) - result["duration_s"] * 1000 / c.HOP_MS) > 1
        ):
            raise ValueError(f"Expected {c.HOP_MS} ms pitch frames")
        for frame in track:
            _float(frame, positive=True)
    else:
        for key, enum in (("room", RoomClass), ("scene", Scene)):
            if result[key] is not None:
                _choice(result[key], get_args(enum))
        _float(result["snr_db"])
        _float(result["rt60_s"])
        if result["rt60_s"] is not None and result["rt60_s"] < 0:
            raise ValueError("Negative RT60")
