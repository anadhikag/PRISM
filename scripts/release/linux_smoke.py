"""Offline CPU import and numerical checks. Public weights are opt-in."""

import argparse
import io
import os
import platform
import sys
from importlib import metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-models", action="store_true")
    parser.add_argument("--full-assets", action="store_true")
    args = parser.parse_args()
    if args.full_assets:
        from scripts.release.stage_runtime import ROOT, pins, verify

        verify(ROOT / ".cache", pins()[0])
        assert os.getenv("PRISM_STYLE", "recovery-v2") == "recovery-v2"
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    import av
    import ctranslate2
    import faster_whisper
    import gradio
    import numpy as np
    import pyworld
    import sklearn
    import soundfile
    import speechbrain
    import torch
    import torchaudio

    import app
    from prism.ui import layout
    from prism.voice import api as voice

    print(sys.version, platform.machine(), torch.__version__, torchaudio.__version__)
    print(gradio.__version__, sklearn.__version__, speechbrain.__version__, av.__version__)
    print(soundfile.__libsndfile_version__, pyworld.__version__, faster_whisper.__version__)
    print("Torch threads", torch.get_num_threads(), torch.get_num_interop_threads())
    assert sys.version_info[:2] == (3, 11)
    assert platform.machine() in {"AMD64", "x86_64"}
    assert torch.__version__ == torchaudio.__version__ == "2.8.0+cpu"
    assert torch.version.cuda is None and (torch.ones(2) @ torch.ones(2)).item() == 2
    assert not any(
        d.name.lower().startswith(("nvidia-", "triton")) for d in metadata.distributions()
    )
    assert "int8" in ctranslate2.get_supported_compute_types("cpu")
    x = (0.1 * np.sin(2 * np.pi * 180 * np.arange(32000) / 16000)).astype(np.float32)
    wav = io.BytesIO()
    soundfile.write(wav, x, 16000, format="WAV")
    wav.seek(0)
    x, rate = soundfile.read(wav, dtype="float32")
    assert rate == 16000
    y = voice.modify(x, semitones=2)
    assert y.shape == x.shape and np.isfinite(y).all()
    assert abs(voice.style(y)["f0_hz"] - 180 * 2 ** (2 / 12)) < 4
    assert callable(app.main) and layout.build() is not None
    if args.public_models or args.full_assets:
        from prism.content import api as content

        assert content.metadata()["model"] == "base.en"
        assert isinstance(content.transcribe(x)["text"], str)
        assert voice.speaker(x)["vector"].shape == (192,)
        print("Pinned public models loaded and executed on a synthetic tone")
    if args.full_assets:
        import pipeline

        for room, noise in (("bedroom", "traffic"), ("cathedral", "forest")):
            result = pipeline.generate(x, pipeline.Settings(room=room, noise=noise))
            assert result.measured and not result.warnings and not result.measured.warnings
            assert result.measured.style["emotion"] and result.measured.estimate["room"]
        print("Verified recovery-v2, room classifier and both noise renders")
    print("CPU smoke passed")


if __name__ == "__main__":
    main()
