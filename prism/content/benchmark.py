"""Offline paired CPU validation. Run with python -m prism.content.benchmark --dataset PATH."""

import argparse
import csv
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from statistics import median
from time import perf_counter

import config
from prism.content import api, fetch
from prism.content.dataset import COUNT, prepare
from prism.content.scoring import score

REPORTS = config.REPORTS / "content"


def measure(model, x, reference):
    texts = []
    times = []
    for _ in range(3):
        start = perf_counter()
        text = api.decode(model, x)
        times.append(perf_counter() - start)
        texts.append(text)
    result = score(reference, texts[0], provenance="dataset")
    if result["wer"] is None:
        raise ValueError("Unscorable validation transcript")
    fields = (
        "reference_words",
        "hits",
        "substitutions",
        "insertions",
        "deletions",
        "wer",
        "number_errors",
        "number_words",
        "number_wer",
    )
    changes = [op for op in result["alignment"] if op["type"] != "equal"]
    warm = median(times)
    return dict(
        **{key: result[key] for key in fields},
        run1_s=times[0],
        run2_s=times[1],
        run3_s=times[2],
        median_s=warm,
        rtf=warm * config.SAMPLE_RATE / len(x),
        consistent=len(set(texts)) == 1,
    ), changes


def evaluate(name, clips, validation):
    import psutil

    if any(c.ids[0] not in validation for c in clips):
        raise ValueError("Non-validation input")
    process = psutil.Process()
    start = perf_counter()
    model = api.load_model(fetch.verified_model(name))
    init = perf_counter() - start
    api.decode(model, clips[0].samples())
    rows = []
    for clip in clips:
        row = dict(
            model=name,
            revision=fetch.specification(name)[1],
            **clip.manifest(),
            init_s=init,
            failure="",
        )
        try:
            metrics, changes = measure(model, clip.samples(), clip.reference)
        except (RuntimeError, ValueError) as exc:
            row["failure"] = type(exc).__name__
            print(name, clip.uid, exc, flush=True)
        else:
            row.update(metrics)
            print(name, clip.uid, round(metrics["median_s"], 4), changes, flush=True)
        row["rss_mib"] = process.memory_info().rss / 2**20
        rows.append(row)
    return rows


def aggregate(rows):
    valid = [r for r in rows if not r["failure"]]
    totals = {
        key: sum(r[key] for r in valid)
        for key in (
            "reference_words",
            "hits",
            "substitutions",
            "insertions",
            "deletions",
            "number_errors",
            "number_words",
        )
    }
    errors = sum(totals[k] for k in ("substitutions", "insertions", "deletions"))
    rtf = median(r["rtf"] for r in valid) if valid else None
    return dict(
        **totals,
        valid=len(valid),
        failed=[r["utterance_id"] for r in rows if r["failure"]],
        wer=errors / totals["reference_words"] if valid else None,
        number_wer=totals["number_errors"] / totals["number_words"] if valid else None,
        median_s=median(r["median_s"] for r in valid) if valid else None,
        median_rtf=rtf,
        estimated_5s=5 * rtf if valid else None,
        init_s=rows[0]["init_s"] if rows else None,
        max_sampled_rss_mib=max((r["rss_mib"] for r in rows), default=None),
        inconsistent=[r["utterance_id"] for r in valid if not r["consistent"]],
    )


def recommend(results):
    if any(
        name not in results or results[name]["valid"] != COUNT or results[name]["failed"]
        for name in fetch.MODELS
    ):
        return None
    eligible = [name for name in fetch.MODELS if results[name]["estimated_5s"] < 4]
    if not eligible:
        return "tiny.en (provisional, both missed latency)"
    return min(eligible, key=lambda name: results[name]["wer"])


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def benchmark(dataset, output=REPORTS):
    groups, clips, digest = prepare(dataset)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "speaker_splits.json", dict(**groups, archive_sha256=digest))
    write_csv(output / "asr_validation_manifest.csv", [c.manifest() for c in clips])
    results = {}
    rows = []
    for name in fetch.MODELS:
        with ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            batch = pool.submit(evaluate, name, clips, groups["validation"]).result()
        if [r["utterance_id"] for r in batch] != [c.uid for c in clips]:
            raise ValueError("Unpaired benchmark")
        results[name] = aggregate(batch)
        rows.extend(batch)
    write_csv(output / "asr_benchmark.csv", rows)
    summary = dict(models=results, recommendation=recommend(results))
    write_json(output / "asr_summary.json", summary)
    print(json.dumps(summary, indent=2, allow_nan=False))
    if summary["recommendation"] is None:
        raise RuntimeError("Incomplete benchmark")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    benchmark(parser.parse_args().dataset)
