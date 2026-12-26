"""Session-local orchestration. Rendering owns both room and noise, in that order."""

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from time import perf_counter
from typing import Literal
from uuid import uuid4

import config
import contracts as ct
from prism.acoustics import api as acoustics
from prism.content import api as content
from prism.voice import api as voice


@dataclass(frozen=True)
class Modules:
    transcribe: Callable[[ct.Waveform], ct.Transcript] | None = content.transcribe
    speaker: Callable[[ct.Waveform], ct.Speaker] | None = voice.speaker
    style: Callable[[ct.Waveform], ct.Style] | None = voice.style
    estimate: Callable[[ct.Waveform], ct.Estimate] | None = acoustics.estimate
    modify: ct.Modifier | None = voice.modify
    render: ct.Renderer | None = acoustics.render


@dataclass(frozen=True)
class Settings:
    room: ct.Room = "dry"
    noise: ct.Noise = "none"
    snr_db: float = config.DEFAULT_SNR
    semitones: float = 0.0
    seed: int = config.DEFAULT_SEED

    def __post_init__(self):
        ct.validate_pitch(self.semitones)
        ct.validate_render(self.room, self.noise, self.snr_db, self.seed)


def varying(a, b):
    keys = [k for k in vars(a) if getattr(a, k) != getattr(b, k)]
    if "snr_db" in keys and "none" in (a.noise, b.noise):
        keys.remove("snr_db")
    return keys


def validate_comparison(a: Settings, b: Settings):
    if len(varying(a, b)) != 1 or a.seed != b.seed:
        raise ValueError("Scoring requires one changed control and a fixed seed")
    if a.snr_db != b.snr_db and a.noise == "none":
        raise ValueError("SNR has no effect without noise")


@dataclass(frozen=True)
class ProcessingWarning:
    stage: str
    message: str


@dataclass
class Analysis:
    transcribe: ct.Transcript | None = None
    speaker: ct.Speaker | None = None
    style: ct.Style | None = None
    estimate: ct.Estimate | None = None
    samples: int = 0
    stages: dict = field(default_factory=dict)
    warnings: list[ProcessingWarning] = field(default_factory=list)


@dataclass
class Variant:
    requested: Settings
    audio: ct.Waveform | None = None
    measured: Analysis | None = None
    stages: dict = field(default_factory=dict)
    revision: str = field(default_factory=lambda: uuid4().hex)
    warnings: list[ProcessingWarning] = field(default_factory=list)


@dataclass
class Comparison:
    differences: str | None = None
    wer: float | None = None
    cosine: float | None = None
    pitch_drift: float | None = None
    room: ct.RoomClass | None = None


@dataclass
class ExportMetadata:
    run_id: str
    hashes: dict[str, str]
    revisions: dict[str, str]
    timings: dict[str, float]
    sample_rate: int = config.SAMPLE_RATE


def immutable(x):
    x = x.copy()
    x.flags.writeable = False
    return x


@dataclass
class Session:
    run_id: str = field(default_factory=lambda: uuid4().hex)
    source: ct.Waveform | None = None
    analysis: Analysis | None = None
    variants: dict[str, Variant] = field(default_factory=dict)
    comparisons: dict[str, Comparison] = field(default_factory=dict)
    export: ExportMetadata | None = None

    def replace(self, x: ct.Waveform | None = None):
        self.run_id = uuid4().hex
        self.source = self.analysis = self.export = None
        self.variants.clear()
        self.comparisons.clear()
        if x is not None:
            ct.validate_audio(x, source=True)
            self.source = immutable(x)

    def publish(self, run_id: str, clip: Literal["A", "B"], result: Variant) -> bool:
        if self.run_id != run_id or self.source is None:
            return False
        self.variants[clip] = result
        self.comparisons.clear()
        self.export = None
        return True


def _invoke(stage, fn, warnings, x, **kwargs):
    if fn is None:
        warnings.append(ProcessingWarning(stage, "Module disconnected"))
        return None
    try:
        result = fn(immutable(x), **kwargs)
    except (NotImplementedError, ct.MissingWeights) as exc:
        warnings.append(ProcessingWarning(stage, str(exc)))
        return None
    if stage in ("modify", "render"):
        ct.validate_audio(result)
    else:
        ct.validate_result(stage, result)
    return result


def analyse(x: ct.Waveform, modules: Modules = Modules(), *, isolate=False) -> Analysis:
    ct.validate_audio(x)
    result = Analysis(samples=len(x))
    for name in ("transcribe", "speaker", "style", "estimate"):
        start = perf_counter()
        try:
            setattr(result, name, _invoke(name, getattr(modules, name), result.warnings, x))
        except Exception as error:
            if not isolate:
                raise
            logging.getLogger(__name__).error("%s failed (%s)", name, type(error).__name__)
            result.warnings.append(ProcessingWarning(name, "Analysis failed"))
        finally:
            result.stages[name] = perf_counter() - start
    return result


def generate(
    source: ct.Waveform, settings: Settings, modules: Modules = Modules(), *, controlled=False
) -> Variant:
    ct.validate_audio(source, source=True)
    out = Variant(settings)
    start = perf_counter()
    x = _invoke("modify", modules.modify, out.warnings, source, semitones=settings.semitones)
    out.stages["modify"] = perf_counter() - start
    if x is not None and len(x) != len(source):
        raise ValueError("Pitch changed sample count")
    if x is None:
        if settings.semitones or controlled:
            return out
        x = source
    start = perf_counter()
    y = _invoke(
        "render",
        modules.render,
        out.warnings,
        x,
        room=settings.room,
        noise=settings.noise,
        snr_db=settings.snr_db,
        seed=settings.seed,
    )
    out.stages["render"] = perf_counter() - start
    if y is None:
        if (
            controlled
            or settings.room != "dry"
            or settings.noise != "none"
            or len(out.warnings) > 1
        ):
            return out
        y = x
    if len(y) < len(source):
        raise ValueError("Render truncated source")
    out.audio = immutable(y)
    crop = out.audio[: len(source)] if controlled else out.audio
    out.measured = analyse(crop, modules, isolate=controlled)
    return out
