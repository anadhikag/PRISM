import json

import pytest

from prism.content.scoring import normalize, score

pytest.importorskip("jiwer")


@pytest.mark.parametrize(
    "text", ["hello world", "HELLO WORLD!", "  hello   world  ", "“Hello”—world…"]
)
def test_equal(text):
    r = score("hello world", text, provenance="confirmed")
    assert r["wer"] == 0 and r["hypothesis"] == text
    assert normalize("It’s a well-known café") == normalize("it's a well known cafe\u0301")


@pytest.mark.parametrize(
    ("hyp", "errors"),
    [
        ("the quick brown", (0, 1, 0)),
        ("the quick round fox", (1, 0, 0)),
        ("the quick quick brown fox", (0, 0, 1)),
        ("", (0, 4, 0)),
        ("the black cat", (2, 1, 0)),
        ("the quick brown fox a b c d e", (0, 0, 5)),
    ],
)
def test_counts(hyp, errors):
    r = score("The quick brown fox", hyp, provenance="dataset")
    json.dumps(r, allow_nan=False)
    assert (r["substitutions"], r["deletions"], r["insertions"]) == errors
    assert r["wer"] == sum(errors) / 4
    counts = dict(equal=0, substitute=0, insert=0, delete=0)
    for op in r["alignment"]:
        for side in ["reference", "hypothesis"]:
            tokens = r["normalized_" + side].split()
            assert tokens[slice(*op[side + "_span"])] == op[side + "_tokens"]
        counts[op["type"]] += max(len(op["reference_tokens"]), len(op["hypothesis_tokens"]))
    assert counts == dict(
        equal=r["hits"], substitute=errors[0], delete=errors[1], insert=errors[2]
    )


@pytest.mark.parametrize("ref", [None, "", "   ", "...!"])
def test_absent(ref):
    assert score(ref, "hello", provenance="confirmed")["wer"] is None
    r = score("yes", None, provenance="dataset")
    assert r["mode"] == "unavailable" and r["wer"] is r["deletions"] is None


@pytest.mark.parametrize("status", ["none", "asr", "edited"])
def test_disagreement(status):
    args = dict(provenance=status, source_asr="a b")
    assert score("draft", "a b", **args)["disagreement"] is None
    r = score("draft", "a b c", target="A", **args)
    assert r["wer"] is r["number_wer"] is None
    assert r["mode"] == "ASR disagreement" and r["disagreement"] == 0.5
    assert r["insertions"] == 1 and r["reference"] == "draft"
    assert score(None, "a", source_asr="", target="B")["disagreement"] is None
    assert score("a b", "a b", target="B", **args)["disagreement"] == 0


def test_numbers():
    r = score(
        "Does the blue robot have six wheels?",
        "Does the blue robot have 6 wheels?",
        provenance="confirmed",
    )
    assert r["wer"] == 1 / 7 and r["number_wer"] == 0
    for text in ("to too for won", "$6", "6:30", "6.3", "6-7", "06", "A6", "10", "6/7"):
        assert normalize(text, numbers=True) == normalize(text)
