"""Content state attached to a single foundation Session."""

from dataclasses import dataclass, field

from pipeline import Session, varying
from prism.content.scoring import normalize, score

IDS = ("source", "A", "B")


@dataclass
class ContentSession(Session):
    draft: str = ""
    provenance: str = "none"
    timings: dict = field(default_factory=dict)
    models: dict = field(default_factory=dict)
    pending: bool = False
    version: int = 0
    jobs: dict = field(default_factory=dict)

    def invalidate(self):
        self.version += 1
        self.export = None

    def replace(self, x=None):
        super().replace(x)
        self.draft = ""
        self.provenance = "none"
        self.pending = False
        self.jobs.clear()
        self.timings.clear()
        self.models.clear()
        self.invalidate()

    def publish(self, run_id, clip, result):
        if not super().publish(run_id, clip, result):
            return False
        self.timings.pop(clip, None)
        self.models.pop(clip, None)
        self.invalidate()
        return True

    def update_reference(self, run_id, text, *, confirm=False):
        if self.source is None or self.run_id != run_id:
            return False
        if confirm and not normalize(text):
            raise ValueError("Enter at least one word before confirming.")
        if self.draft != text or confirm:
            self.draft = text
            self.provenance = "confirmed" if confirm else "edited"
            self.invalidate()
        return True

    def recording(self, key):
        if key == "source":
            return self.source, self.analysis
        variant = self.variants.get(key)
        if variant is None or variant.audio is None:
            return None, None
        return variant.audio, variant.measured

    def transcript(self, key):
        _, analysis = self.recording(key)
        if analysis and analysis.transcribe is not None:
            return analysis.transcribe["text"]
        return None

    def evaluations(self):
        source = self.transcript("source")
        return {
            key: score(
                self.draft,
                self.transcript(key),
                target=key,
                provenance=self.provenance,
                source_asr=source,
            )
            for key in IDS
        }

    def mode(self):
        if any(self.recording(k)[0] is None for k in "AB"):
            return dict(mode="incomplete", factors=[])
        factors = varying(self.variants["A"].requested, self.variants["B"].requested)
        mode = "identical"
        if factors:
            mode = (
                "controlled" if len(factors) == 1 and "seed" not in factors else "exploratory"
            )
        return dict(mode=mode, factors=factors)

    def comparison_warning(self):
        if self.mode()["mode"] == "exploratory":
            return "Descriptive scores only. Multiple factors or different seeds."
        return None
