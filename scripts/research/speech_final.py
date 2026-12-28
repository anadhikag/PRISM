"""Stream the frozen LibriSpeech selection and persist per-take measurements."""

import csv
import hashlib
import io
import tarfile
from collections import Counter
from zipfile import ZipFile

import numpy as np
import soundfile as sf

from prism.acoustics import api, features, model, train
from prism.acoustics import controlled as c
from prism.content import api as asr
from prism.content import scoring
from prism.voice import api as voice
from scripts.research import freeze as f


def load(split):
    groups = {}
    tracks = {}
    with ZipFile(f.ROOM) as z:
        prefix = ".cache/acoustics/"
        rows = list(csv.DictReader(io.StringIO(z.read(prefix + "model/manifest.csv").decode())))
        train.check_disjoint(rows)
        for r in rows:
            if r["split"] != split:
                continue
            source = r["source"]
            f.require(
                int(source.split("/")[0])
                == int(r["speaker"])
                == int(source.split("/")[-1].split("-")[0])
            )
            r["noise_seed"] = c.noise_seed(split, source)
            groups.setdefault(source, []).append(r)
        speakers = c.VAL if split == "val" else c.TEST
        f.require(
            Counter(int(g[0]["speaker"]) for g in groups.values()) == dict.fromkeys(speakers, 5)
        )
        f.require(len({r["rir_seed"] for g in groups.values() for r in g}) == 160)
        for g in groups.values():
            f.require([r["room"] for r in g] == list(model.LABELS))
        for scene in ("traffic", "forest"):
            key = split + "/" + scene
            raw = z.read(prefix + "noise/" + key + ".wav")
            f.require(hashlib.sha256(raw).hexdigest() == f.read(f.LOCK)["room"]["noise"][key])
            tracks[key], rate = sf.read(io.BytesIO(raw))
            f.require(rate == 16000 and tracks[key].ndim == 1)
    if split == "val":
        groups = dict(list(groups.items())[:1])
    refs = {}
    chapters = {s.rsplit("/", 1)[0] for s in groups}
    audio = {}
    with tarfile.open(f.SPEECH, "r|gz") as tar:
        for member in tar:
            src = member.name.removeprefix("LibriSpeech/dev-clean/")
            if src in groups:
                x, rate = sf.read(io.BytesIO(tar.extractfile(member).read()), dtype="float32")
                f.require(rate == 16000 and x.ndim == 1 and 48000 <= len(x) <= 128000)
                audio[src] = x
            elif src.endswith(".trans.txt") and src.rsplit("/", 1)[0] in chapters:
                for line in tar.extractfile(member).read().decode().splitlines():
                    uid, text = line.split(" ", 1)
                    refs[uid] = text
    f.require(groups.keys() == audio.keys())
    return groups, audio, refs, tracks


def classify(clips, forests):
    # Batch the exact audible windows, then average per recording.
    blocks = [
        [features.extract(w) for w in features.windows(x) if np.abs(w).max() > 1e-4]
        for x in clips
    ]
    f.require(all(blocks))
    indices = np.cumsum(list(map(len, blocks)))[:-1]
    matrix = np.concatenate(blocks)
    for name, forest in forests.items():
        probs = np.split(forest.predict_proba(matrix), indices)
        yield name, [str(forest.classes_[p.mean(axis=0).argmax()]) for p in probs]


def primary(x, group, ref, folder):
    clips = []
    records = []
    for row in group:
        preset = row["room"]
        full = api.render(x, room=preset, seed=int(row["rir_seed"]))
        y = full[: len(x)]
        if preset == "dry":
            f.require(np.array_equal(x, full))
        else:
            f.require(len(full) > len(x))
        clips.append(y)
        sf.write(folder / (preset + ".wav"), full, 16000, subtype="FLOAT")
        transcript = asr.transcribe(y)["text"]
        edits = scoring.score(ref, transcript, provenance="dataset")
        f.require(edits["wer"] is not None)
        vector = voice.speaker(y)["vector"].astype(float)
        pitch = voice.style(y)["f0_hz"]
        if preset == "dry":
            base = vector
            hz = pitch
        cosine = float(base @ vector / (np.linalg.norm(vector) * np.linalg.norm(base)))
        drift = float(abs(12 * np.log2(pitch / hz))) if hz and pitch else None
        counts = {
            k: edits[k]
            for k in (
                "hits",
                "substitutions",
                "deletions",
                "insertions",
                "reference_words",
                "hypothesis_words",
                "wer",
            )
        }
        records.append(
            dict(
                room=preset,
                truth=model.LABELS[preset],
                samples=len(x),
                playback=len(full),
                cosine=cosine,
                drift=drift,
                **counts,
            )
        )
    return clips, records


def take(src, x, g, refs, tracks, forests, folder, dev):
    uid = src.split("/")[-1].split(".")[0]
    key = hashlib.sha256(uid.encode()).hexdigest()[:12]
    folder = folder / key
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "result.json"
    if path.exists():
        result = f.read(path)
        f.require(result["uid"] == uid)
        return result
    before = x.tobytes()
    x.flags.writeable = False
    clips, rows = primary(x, g, refs[uid], folder)
    for r in rows:
        r.update(id=key, condition="primary")
    for scene, snr in c.GRID:
        for label, clip in c.fixtures(x, g, tracks, (scene, snr)):
            clips.append(clip)
            rows.append(dict(id=key, condition=scene + (f" {snr}" if snr else ""), truth=label))
    for name, pred in classify(clips, forests):
        for r, guess in zip(rows, pred, strict=True):
            r[name] = guess
        if dev:
            for i in (0, 2, 5, 11, 47):
                f.require(pred[i] == model.predict_room(forests[name], clips[i]))
    f.require(x.tobytes() == before and len(rows) == 48)
    result = dict(uid=uid, rows=rows, reference=refs[uid])
    f.save(path, result)
    return result


def summarize(rows):
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    results = {}
    for cond in dict.fromkeys(r["condition"] for r in rows):
        subset = [r for r in rows if r["condition"] == cond]
        truth = [r["truth"] for r in subset]
        f.require(len(set(Counter(truth).values())) == 1 and set(truth) == set(c.LABELS))
        result = results[cond] = {}
        for key in ("original", "corrected"):
            pred = [r[key] for r in subset]
            cm = confusion_matrix(truth, pred, labels=c.LABELS)
            p, r, fs, n = precision_recall_fscore_support(
                truth, pred, labels=c.LABELS, zero_division=0
            )
            result[key] = dict(
                accuracy=float(cm.trace() / len(pred)),
                macro_f1=float(fs.mean()),
                confusion=cm.tolist(),
                precision=p.tolist(),
                recall=r.tolist(),
                f1=fs.tolist(),
                support=n.tolist(),
                errors=int(len(pred) - cm.trace()),
            )
    return results


def corpus(rows):
    totals = {
        k: sum(r[k] for r in rows)
        for k in (
            "hits",
            "substitutions",
            "deletions",
            "insertions",
            "reference_words",
            "hypothesis_words",
        )
    }
    f.require(
        totals["reference_words"]
        == totals["hits"] + totals["substitutions"] + totals["deletions"]
    )
    totals["wer"] = (
        sum(totals[k] for k in ("substitutions", "deletions", "insertions"))
        / totals["reference_words"]
    )
    totals["n"] = len(rows)
    for key in ("cosine", "drift", "wer"):
        valid = [r for r in rows if r[key] is not None]
        totals[key + "_valid"] = len(valid)
        totals[key + "_missing"] = len(rows) - len(valid)
        if valid:
            worst = (min if key == "cosine" else max)(valid, key=lambda r: r[key])
            totals[key + "_worst"] = worst["id"]
            totals[key + "_extreme"] = worst[key]
            if key != "wer":
                totals[key] = float(np.median([r[key] for r in valid]))
    return totals


def run():
    final = f.start("speech")
    import torch

    torch.set_num_threads(1)
    split = "test" if final else "val"
    groups, audio, refs, tracks = load(split)
    forests = dict(original=model.load(f.OLD), corrected=model.load(f.NEW))
    rows = []
    ids = {}
    for i, (src, g) in enumerate(groups.items(), 1):
        result = take(src, audio[src], g, refs, tracks, forests, f.private() / split, not final)
        rows.extend(result["rows"])
        ids[result["rows"][0]["id"]] = result["uid"]
        print(split, i, "complete", flush=True)
    scores = summarize(rows)
    primary_rows = [r for r in rows if r["condition"] == "primary"]
    totals = {
        room: corpus([r for r in primary_rows if r["room"] == room]) for room in model.LABELS
    }
    totals["pooled"] = corpus(primary_rows)
    if not final:
        with open("reports/acoustics/controlled_v2/predictions.csv") as file:
            known = [r for r in csv.DictReader(file) if r["source"] == result["uid"]]
        f.require(len(known) == 44)
        for a, b in zip(known, rows[4:], strict=True):
            f.require(
                all(a[k] == b[k] for k in ("truth", "condition", "original", "corrected"))
            )
        f.passed("speech")
        return
    f.require(len(ids) == 40)
    f.save(f.OUT / "speech_split.json", ids)
    f.save(f.OUT / "speech.json", dict(content=totals, classifiers=scores))
    c.table(f.OUT / "scores.csv", primary_rows)
    c.table(f.OUT / "grid.csv", [r for r in rows if r["condition"] != "primary"])


if __name__ == "__main__":
    run()
