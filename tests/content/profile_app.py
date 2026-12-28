"""Opt-in local server instrumentation. No audio, paths or text in probe output."""

import os
import sys
from functools import wraps
from time import perf_counter

import psutil


def main():
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    os.environ["HF_HUB_OFFLINE"] = "1"
    proc = psutil.Process()
    import app
    from prism.content import api
    from prism.ui import callbacks as cb
    from prism.ui import layout

    def observe(module, name):
        fn = getattr(module, name)
        count = 0

        @wraps(fn)
        def measured(*args, **kwargs):
            nonlocal count
            if name == "load_model":
                print("pre-load RSS", round(proc.memory_info().rss / 2**20, 1), flush=True)
            start = perf_counter()
            result = fn(*args, **kwargs)
            elapsed = perf_counter() - start
            count += 1
            print(
                name,
                count,
                round(elapsed, 4),
                round(proc.memory_info().rss / 2**20, 1),
                flush=True,
            )
            if name == "build":
                assert api._model is None and "faster_whisper" not in sys.modules
            return result

        setattr(module, name, measured)

    for module, name in [
        (layout, "build"),
        (api, "verified_model"),
        (api, "load_model"),
        (api, "decode"),
        (cb, "analyse"),
        (cb, "load_wav"),
        (cb, "download"),
    ]:
        observe(module, name)
    app.main()


if __name__ == "__main__":
    main()
