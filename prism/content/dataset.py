"""Prepare dev-clean without extracting anything or reading held-out transcripts."""

import re
import tarfile
from dataclasses import dataclass
from hashlib import file_digest, sha256
from io import BytesIO
from pathlib import Path

import soundfile as sf

import config
import contracts

PREFIX = "LibriSpeech/dev-clean/"
COUNT = 10


@dataclass(frozen=True)
class Clip:
    uid: str
    frames: int
    audio: bytes
    reference: str

    @property
    def ids(self):
        return tuple(map(int, self.uid.split("-")))

    def manifest(self):
        speaker, chapter, _ = self.ids
        return dict(
            utterance_id=self.uid,
            speaker_id=speaker,
            chapter_id=chapter,
            duration_s=self.frames / config.SAMPLE_RATE,
            split="validation",
            audio_sha256=sha256(self.audio).hexdigest(),
            provenance="dataset",
        )

    def samples(self):
        x, rate = sf.read(BytesIO(self.audio), dtype="float32")
        if rate != config.SAMPLE_RATE or len(x) != self.frames:
            raise ValueError("Invalid FLAC length or rate")
        contracts.validate_audio(x, source=True)
        return x


def split_speakers(ids):
    ids = sorted(map(int, ids))
    if len(ids) != 40 or len(set(ids)) != 40:
        raise ValueError("Expected 40 unique dev-clean speakers")
    groups = dict(train=ids[:24], validation=ids[24:32], test=ids[32:])
    assert len(set().union(*groups.values())) == 40
    return groups


def select(clips, validation):
    rate = config.SAMPLE_RATE
    buckets = {s: [] for s in sorted(validation)}
    for clip in clips:
        speaker = clip.ids[0]
        if speaker not in buckets:
            raise ValueError("Non-validation speaker")
        if config.SOURCE_MIN_S * rate <= clip.frames <= config.SOURCE_MAX_S * rate:
            buckets[speaker].append(clip)
    for bucket in buckets.values():
        bucket.sort(
            key=lambda c: (
                not 3 * rate <= c.frames <= 8 * rate,
                abs(c.frames - 5 * rate),
                c.ids,
            )
        )
    chosen = []
    for i in range(COUNT):
        for bucket in buckets.values():
            if i < len(bucket):
                chosen.append(bucket[i])
                if len(chosen) == COUNT:
                    return chosen
    raise ValueError("Insufficient validation audio")


def check_directories(files, directories):
    parents = {
        prefix for path in files for prefix in (path.split("/")[0], path.rsplit("/", 1)[0])
    }
    if directories - parents:
        raise ValueError("Empty or unexpected dev-clean directory")
    return files


def archive_files(tar):
    files = {}
    directories = set()
    for item in tar:
        name = item.name
        if (
            any(p in ("", ".", "..") for p in name.split("/"))
            or "\\" in name
            or ":" in name
            or not (item.isdir() or item.isfile())
        ):
            raise ValueError("Unsafe archive entry")
        if item.isdir():
            if name not in ("LibriSpeech", PREFIX.rstrip("/")):
                if not name.startswith(PREFIX):
                    raise ValueError("Unexpected archive directory")
                directories.add(name[len(PREFIX) :])
            continue
        if re.fullmatch(r"LibriSpeech/(LICENSE|README|CHAPTERS|SPEAKERS|BOOKS)\.TXT", name):
            continue
        if not name.startswith(PREFIX) or name[len(PREFIX) :] in files:
            raise ValueError("Unexpected or duplicate archive path")
        files[name[len(PREFIX) :]] = item
    return check_directories(files, directories)


def directory_files(root):
    files = {}
    directories = set()
    for path in root.rglob("*"):
        if path.is_symlink() or path.resolve() != path.absolute():
            raise ValueError("Linked dataset entry")
        if path.is_file():
            files[path.relative_to(root).as_posix()] = path
        else:
            directories.add(path.relative_to(root).as_posix())
    return check_directories(files, directories)


def _prepare(files, open_file):
    audio = set()
    chapters = set()
    transcripts = set()
    for path in files:
        match = re.fullmatch(
            r"([1-9][0-9]*)/([1-9][0-9]*)/\1-\2(-[0-9]{4}\.flac|\.trans\.txt)", path
        )
        if not match:
            raise ValueError(f"Invalid dev-clean path {path}")
        chapter = match[1], match[2]
        if path.endswith(".flac"):
            chapters.add(chapter)
            audio.add(Path(path).stem)
        else:
            transcripts.add(chapter)
    if chapters != transcripts:
        raise ValueError("Missing chapter audio or transcript")
    groups = split_speakers({s for s, _ in chapters})
    validation = groups["validation"]
    refs = {}
    recordings = {}
    # Preserve archive order for one sequential pass after indexing paths.
    for path, entry in files.items():
        speaker, chapter, name = path.split("/")
        if int(speaker) not in validation:
            continue
        with open_file(entry) as stream:
            data = stream.read(8_000_001)
        if len(data) > 8_000_000:
            raise ValueError("Oversized dev-clean member")
        if name.endswith(".txt"):
            for line in data.decode("utf-8").splitlines():
                uid, _, text = line.partition(" ")
                if (
                    uid in refs
                    or uid not in audio
                    or not text.strip()
                    or not uid.startswith(f"{speaker}-{chapter}-")
                ):
                    raise ValueError("Duplicate or invalid transcript")
                refs[uid] = text
        else:
            info = sf.info(BytesIO(data))
            if (info.format, info.channels, info.samplerate) != ("FLAC", 1, config.SAMPLE_RATE):
                raise ValueError("Expected mono 16 kHz FLAC")
            recordings[Path(name).stem] = (info.frames, data)
    if recordings.keys() != refs.keys():
        raise ValueError("Missing validation transcript")
    clips = (Clip(uid, frames, data, refs[uid]) for uid, (frames, data) in recordings.items())
    return groups, select(clips, validation)


def prepare(dataset):
    path = Path(dataset).resolve()
    if path.is_dir():
        if (path / PREFIX).is_dir():
            path = path / PREFIX
        if path.name != "dev-clean":
            raise ValueError("Expected LibriSpeech/dev-clean")
        groups, clips = _prepare(directory_files(path), lambda p: p.open("rb"))
        return groups, clips, None
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    with tarfile.open(path, "r:gz") as tar:
        groups, clips = _prepare(archive_files(tar), tar.extractfile)
    return groups, clips, digest
