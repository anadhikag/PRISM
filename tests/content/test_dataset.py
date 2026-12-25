import tarfile
from io import BytesIO

import numpy as np
import pytest
import soundfile as sf

from prism.content.dataset import Clip, prepare, select, split_speakers


@pytest.fixture
def root(tmp_path):
    root = tmp_path / "LibriSpeech" / "dev-clean"
    stream = BytesIO()
    sf.write(stream, np.full(16000, 0.1), 16000, format="FLAC")
    for s in range(1, 41):
        chapter = root / str(s) / "7"
        chapter.mkdir(parents=True)
        lines = []
        for n in range(2):
            uid = f"{s}-7-{n:04}"
            (chapter / (uid + ".flac")).write_bytes(
                stream.getvalue() if 25 <= s <= 32 else b"unused"
            )
            lines.append(f"{uid} text {uid}")
        (chapter / f"{s}-7.trans.txt").write_text(
            "\n".join(lines) if 25 <= s <= 32 else "unused"
        )
    return root


def test_prepare(root, tmp_path):
    groups, clips, _ = prepare(root)
    assert groups == dict(
        train=list(range(1, 25)), validation=list(range(25, 33)), test=list(range(33, 41))
    )
    assert [c.ids[0] for c in clips] == [*range(25, 33), 25, 26]
    assert all(c.reference == "text " + c.uid for c in clips)
    assert len(clips[0].samples()) == 16000
    archive = tmp_path / "dev-clean.tar.gz"
    with tarfile.open(archive, "w:gz") as t:
        t.add(root, arcname="LibriSpeech/dev-clean")
    before = set(tmp_path.rglob("*"))
    a = prepare(archive)
    assert a == prepare(archive) and a[:2] == (groups, clips) and len(a[2]) == 64
    assert before == set(tmp_path.rglob("*"))


@pytest.mark.parametrize("action", ["missing", "duplicate", "mismatch", "structure"])
def test_invalid(root, action):
    p = root / "26/7/26-7.trans.txt"
    if action == "missing":
        p.unlink()
    if action == "duplicate":
        p.write_text(p.read_text() + "\n26-7-0000 other")
    if action == "mismatch":
        p.write_text("25-7-0000 other")
    if action == "structure":
        p.rename(p.with_name("25-7.trans.txt"))
    with pytest.raises(ValueError):
        prepare(root)


def test_selection():
    clips = [
        Clip(f"25-7-{i:04}", d * 16000, b"", "x")
        for i, d in enumerate([0, 11, 1, 10, 8, 2, 5, 5, 4, 6, 7, 3])
    ]
    assert [c.ids[-1] for c in select(reversed(clips), [25])] == [
        6,
        7,
        8,
        9,
        10,
        11,
        4,
        5,
        2,
        3,
    ]
    with pytest.raises(ValueError, match="Non-validation"):
        select(clips, [26])
    with pytest.raises(ValueError, match="40"):
        split_speakers(range(39))


@pytest.mark.parametrize(
    "name", ["../escape", "/absolute", "C:/temp", "LibriSpeech/dev-clean/link"]
)
def test_unsafe(tmp_path, name):
    path = tmp_path / "bad.tar.gz"
    with tarfile.open(path, "w:gz") as t:
        entry = tarfile.TarInfo(name)
        if name.endswith("link"):
            entry.type = tarfile.SYMTYPE
        t.addfile(entry)
    with pytest.raises(ValueError, match="Unsafe"):
        prepare(path)
