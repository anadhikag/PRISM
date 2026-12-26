"""Run from the repository root with python -m scripts.release.phase2a1 WAV."""

import argparse
import json
import math
import os
import sys
import threading
from dataclasses import asdict
from hashlib import file_digest
from pathlib import Path
from time import perf_counter as clock

import numpy as np
import psutil

import config
import pipeline
from prism.acoustics import api as acoustics
from prism.acoustics import assets, model
from prism.content import api as content
from prism.content import audio, fetch, scoring
from prism.voice import api as voice


def require(ok, detail):
    if not ok:
        raise RuntimeError(detail)


def verify():
    for name in fetch.MODELS:
        fetch.verified_model(name)
    require(fetch.selected_model() == "base.en", "Expected production ASR")
    for line in Path(__file__).with_name("assets.sha256").read_text().splitlines():
        digest, name = line.split()
        with (config.CACHE / name).open("rb") as stream:
            require(file_digest(stream, "sha256").hexdigest() == digest, name)


def memory():
    return [
        round(x / 2**20, 1)
        for x in (psutil.Process().memory_info().rss, psutil.virtual_memory().available)
    ]


def summarize(result, source, clip):
    require(not result.warnings, str(result.warnings))
    style = result.style
    estimate = result.estimate
    require(style["emotion"] and estimate["room"], "Missing prediction")
    require(all(estimate[k] is None for k in ("scene", "snr_db", "rt60_s")), "Untrained head")
    text = result.transcribe["text"]
    require(text.strip(), "Empty ASR on speech fixture")
    score = scoring.score(None, text, source_asr=source.transcribe["text"], target=clip)
    a, b = source.speaker["vector"].astype(float), result.speaker["vector"].astype(float)
    hz, ref = style["f0_hz"], source.style["f0_hz"]
    return dict(
        asr=True,
        disagreement=score["disagreement"],
        wer=score["wer"],
        cosine=float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))),
        hz=hz,
        shift=12 * math.log2(hz / ref) if hz and ref else None,
        emotion=style["emotion"],
        estimate=estimate,
    )


def compare(x, settings):
    start = clock()
    session = pipeline.Session()
    session.replace(x)
    run = session.run_id
    if len(settings) == 2:
        pipeline.validate_comparison(*settings)
    rows = {}
    timings = {}

    def timed(fn):
        def call(samples, **kwargs):
            before = clock()
            if fn not in (voice.modify, acoustics.render):
                samples = samples[: len(x)]
            result = fn(samples, **kwargs)
            timings[fn.__name__] = clock() - before
            if fn is voice.modify:
                require(len(result) == len(x), "Pitch length")
                if not kwargs["semitones"]:
                    require(result.tobytes() == x.tobytes(), "Pitch bypass")
            return result

        return call

    modules = pipeline.Modules(**{k: timed(v) for k, v in vars(pipeline.Modules()).items()})
    session.analysis = pipeline.analyse(session.source, modules)
    for clip, setting in zip(
        ("source", "A", "B")[: len(settings) + 1], (None, *settings), strict=True
    ):
        if setting is None:
            full = session.source
            measured = session.analysis
        else:
            timings = {}
            variant = pipeline.generate(session.source, setting, modules)
            require(
                not variant.warnings and session.publish(run, clip, variant),
                "Failed or stale edit",
            )
            full = variant.audio
            measured = variant.measured
            tail = {"dry": 0, "bedroom": 5599, "cathedral": 38399}[setting.room]
            require(len(full) == len(x) + tail, "Playback length")
            if setting == pipeline.Settings():
                require(full.tobytes() == x.tobytes(), "Identity")
        row = summarize(measured, session.analysis, clip)
        require(
            measured.style["duration_s"] == len(x) / config.SAMPLE_RATE, "Analysis duration"
        )
        rows[clip] = dict(
            row,
            settings=asdict(setting) if setting else None,
            samples=len(full),
            seconds=len(full) / config.SAMPLE_RATE,
            analysis_samples=len(x),
            stages=timings,
        )
    require(session.source.tobytes() == x.tobytes(), "Mutation")
    if len(settings) == 2:
        a, b = (session.variants[k].audio for k in ("A", "B"))
        require(not np.array_equal(a[: len(x)], b[: len(x)]), "Identical variants")
    return dict(seconds=clock() - start, rows=rows), session


def run(path):
    stats = {}
    start = clock()
    verify()
    x = audio.load_wav(path)
    x.flags.writeable = False
    stats["prepare"] = clock() - start
    stages = {"before": memory()}
    loaded = []
    init = {}
    for name, fn in (
        ("whisper", content.get_model),
        ("ecapa", voice._load_ecapa),
        ("style", voice._load_style_model),
        ("forest", lambda: model.load(assets.cache())),
    ):
        start = clock()
        if name == "style":
            import pyworld

            require(callable(pyworld.dio), "WORLD")
        loaded.append(fn())
        init[name] = clock() - start
        stages[name] = memory()
    S = pipeline.Settings
    bed = S(room="bedroom")
    results = {}
    for label in ("first", "warm1", "warm2", "warm3"):
        results[label], rooms = compare(x, [bed, S(room="cathedral")])
        stages[label] = memory()
    results["identity"], _ = compare(x, [S()])
    results["noise"], noisy = compare(
        x, [S(room="bedroom", noise=n) for n in ("traffic", "forest")]
    )
    for variant in noisy.variants.values():
        require(not np.array_equal(variant.audio, rooms.variants["A"].audio), "Missing noise")
    results["pitch"], _ = compare(x, [S(), S(semitones=2.0)])
    shift = results["pitch"]["rows"]["B"]["shift"]
    require(shift is not None and abs(shift - 2) <= 0.5, "Pitch response")
    current = [content._model, voice._ecapa, voice._style_model, model.load(assets.cache())]
    require(
        all(a is b and a is not None for a, b in zip(loaded, current, strict=True)), "Reload"
    )
    stages["end"] = memory()
    return dict(stats, init=init, memory=stages, results=results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("wav", type=Path)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    attempts = []

    def guard(event, args):
        if event in (
            "socket.connect",
            "socket.getaddrinfo",
            "socket.gethostbyname",
            "socket.sendto",
        ):
            attempts.append(event)
            raise RuntimeError(event)

    sys.addaudithook(guard)
    stop = threading.Event()
    samples = [memory()]

    def poll():
        while not stop.wait(0.1):
            samples.append(memory())

    thread = threading.Thread(target=poll, daemon=True)
    thread.start()
    try:
        output = run(args.wav)
    finally:
        stop.set()
        thread.join()
    require(not attempts, str(attempts))
    output.update(peak=max(r for r, _ in samples), minimum_free=min(f for _, f in samples))
    print(json.dumps(output, allow_nan=False))


if __name__ == "__main__":
    main()
