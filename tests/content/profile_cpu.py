"""Opt-in sequential offline profiling. Never writes the Phase 1B evidence."""

import csv
import json
import os
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from statistics import median
from time import perf_counter

REPORTS = Path("reports/content")


def worker(startup, threads, mode):
    import psutil

    proc = psutil.Process()
    data = dict(startup=startup, threads=threads, mode=mode)
    rss = []

    def sample():
        rss.append(round(proc.memory_info().rss / 2**20, 1))

    def timed(key, fn, *args, **kwargs):
        start = perf_counter()
        result = fn(*args, **kwargs)
        data[key] = data.get(key, 0) + perf_counter() - start
        return result

    def instrument(obj, name):
        original = getattr(obj, name)

        def wrapper(*args, **kwargs):
            data[name + "_calls"] = data.get(name + "_calls", 0) + 1
            return timed(name, original, *args, **kwargs)

        setattr(obj, name, wrapper)

    data["free"] = round(psutil.virtual_memory().available / 2**20)
    psutil.cpu_percent()
    timed("config", import_module, "config")
    api = timed("api", import_module, "prism.content.api")
    api.CPU_THREADS = threads
    data["model"] = api.metadata()["model"]
    import numpy as np

    inputs = [
        np.frombuffer(bytes.fromhex(s), dtype="float32").copy() for s in json.load(sys.stdin)
    ]
    instrument(api.fetch, "directory_for")
    instrument(api.fetch, "file_digest")

    sample()
    original = api.verified_model

    def verify():
        is_file = Path.is_file
        instrument(Path, "is_file")
        try:
            path = original()
        finally:
            Path.is_file = is_file
        timed("whisper", import_module, "faster_whisper")
        instrument(import_module("ctranslate2").models, "Whisper")
        return path

    api.verified_model = verify
    instrument(api, "load_model")
    model = timed("init", api.get_model)
    sample()
    first = timed("first", api.transcribe, inputs[0])
    sample()
    times, texts = [], []
    for x in inputs:
        runs = []
        for _ in range(3 if mode == "threads" else 1):
            start = perf_counter()
            result = api.transcribe(x)
            runs.append(perf_counter() - start)
            sample()
            assert model is api.get_model()
            if len(runs) > 1:
                assert texts[-1] == result["text"]
            else:
                texts.append(result["text"])
        times.append(runs)
    assert first["text"] == texts[0]
    assert (
        data["Whisper_calls"] == data["load_model_calls"] == 1
        and data["file_digest_calls"] == 4
    )
    data.update(
        cpu=psutil.cpu_percent(),
        rss=rss,
        times=times,
        maximum=max(map(max, times)),
        warm=median(t for group in times for t in group),
        rtf=median(
            t * 16000 / len(x) for x, group in zip(inputs, times, strict=True) for t in group
        ),
    )
    print(json.dumps([data, texts]))


def main(dataset):
    import psutil

    from prism.content.dataset import prepare
    from prism.content.scoring import score

    groups, clips, digest = prepare(dataset)
    assert dict(**groups, archive_sha256=digest) == json.loads(
        (REPORTS / "speaker_splits.json").read_text()
    )
    assert groups["validation"] == [3576, 3752, 3853, 5338, 5536, 5694, 5895, 6241]
    assert groups["test"] == [6295, 6313, 6319, 6345, 7850, 7976, 8297, 8842]
    manifest = list(
        csv.DictReader((REPORTS / "asr_validation_manifest.csv").read_text().splitlines())
    )
    assert manifest == [{k: str(v) for k, v in c.manifest().items()} for c in clips]
    rows = list(csv.DictReader((REPORTS / "asr_benchmark.csv").read_text().splitlines()))
    assert len(rows) == 20
    print(
        "cores",
        psutil.cpu_count(False),
        psutil.cpu_count(),
        "MiB",
        psutil.virtual_memory().total / 2**20,
        flush=True,
    )
    seen = {}
    jobs = [(name, 2, "init", 1) for _ in range(3) for name in ("tiny.en", "base.en")]
    jobs.extend(("base.en", n, "threads", 3) for n in (1, 2, 4))
    jobs.extend((name, 2, "audit", 10) for name in ("tiny.en", "base.en"))
    for name, n, mode, count in jobs:
        payload = json.dumps([c.samples().tobytes().hex() for c in clips[:count]])
        code = "from time import perf_counter; t=perf_counter(); from tests.content.profile_cpu import worker; worker(t-%r,%d,%r)"
        out = subprocess.check_output(
            [sys.executable, "-c", code % (perf_counter(), n, mode)],
            input=payload,
            text=True,
            env=dict(os.environ, PRISM_ASR_MODEL=name, HF_HUB_OFFLINE="1"),
        )
        data, texts = json.loads(out)
        print(json.dumps(data), flush=True)
        official = [r for r in rows if r["model"] == name]
        assert len(official) == 10
        for i, text in enumerate(texts):
            assert seen.setdefault((name, i), text) == text
            row = official[i]
            assert manifest[i].items() <= row.items() and not row["failure"]
            result = score(clips[i].reference, text, provenance="dataset")
            for k in "reference_words hits substitutions insertions deletions wer number_errors number_words number_wer".split():
                assert float(row[k]) == result[k], (name, i, k)
    print("Matched all validation counts, rates and repeated texts.")


if __name__ == "__main__":
    main(sys.argv[1])
