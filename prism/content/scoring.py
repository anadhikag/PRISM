"""English transcript scoring. The caller must explicitly attest reference provenance."""

import re
import unicodedata

POLICY = "en-nfc-words-v1"
NUMBER_POLICY = "en-isolated-0-9-v1"
DIGITS = "zero one two three four five six seven eight nine".split()
APOSTROPHES = str.maketrans("‘’ʼ", "'''")


def normalize(text: str, *, numbers=False) -> str:
    """Keep internal apostrophes. Separate words at other punctuation and symbols."""
    text = unicodedata.normalize("NFC", text).lower().translate(APOSTROPHES)
    if numbers:
        # Only convert a lone unsigned digit at whitespace / sentence boundaries.
        text = re.sub(
            r"(?<!\S)([0-9])(?=[.!?,;]?(?:\s|$))",
            lambda m: DIGITS[int(m[1])],
            text,
        )
    text = re.sub(r"(?<!\w)'|'(?!\w)", " ", text)
    return " ".join(re.sub(r"[^\w']|_", " ", text).split())


def score(
    reference: str | None,
    hypothesis: str | None,
    *,
    provenance="none",
    source_asr: str | None = None,
    target="source",
) -> dict:
    """For A/B without trusted text, compare against source_asr, never the draft."""
    if provenance not in ("none", "asr", "edited", "confirmed", "dataset"):
        raise ValueError("Unknown reference provenance")
    if target not in ("source", "A", "B"):
        raise ValueError("Unknown target")
    normalized = normalize(reference) if reference is not None else None
    trusted = provenance in ("confirmed", "dataset") and bool(normalized)
    left = normalized if trusted else None
    if not trusted and target != "source" and source_asr is not None:
        left = normalize(source_asr)
    right = normalize(hypothesis) if hypothesis is not None else None
    result = dict(
        reference=reference,
        hypothesis=hypothesis,
        provenance=provenance,
        target=target,
        normalized_reference=normalized,
        normalized_hypothesis=right,
        source_asr=source_asr,
        normalized_baseline=left,
        reference_words=len(normalized.split()) if normalized is not None else None,
        hypothesis_words=len(right.split()) if right is not None else None,
        baseline_words=len(left.split()) if left is not None else None,
        mode="unavailable",
        policy=POLICY,
        number_policy=NUMBER_POLICY,
        hits=None,
        substitutions=None,
        deletions=None,
        insertions=None,
        wer=None,
        number_wer=None,
        number_errors=None,
        number_words=None,
        disagreement=None,
        alignment=[],
    )
    if left is None or right is None:
        return result

    from jiwer import process_words

    edits = process_words(left, right)
    ref, hyp = left.split(), right.split()
    for op in edits.alignments[0]:
        a, b = op.ref_start_idx, op.ref_end_idx
        c, d = op.hyp_start_idx, op.hyp_end_idx
        result["alignment"].append(
            dict(
                type=op.type,
                reference_span=[a, b],
                hypothesis_span=[c, d],
                reference_tokens=ref[a:b],
                hypothesis_tokens=hyp[c:d],
            )
        )
    for key in ("hits", "substitutions", "deletions", "insertions"):
        result[key] = getattr(edits, key)
    errors = edits.substitutions + edits.deletions + edits.insertions
    if trusted:
        secondary = process_words(
            normalize(reference, numbers=True), normalize(hypothesis, numbers=True)
        )
        result.update(
            mode="WER",
            wer=errors / len(ref),
            number_wer=secondary.wer,
            number_errors=secondary.substitutions + secondary.deletions + secondary.insertions,
            number_words=secondary.hits + secondary.substitutions + secondary.deletions,
        )
    else:
        result.update(mode="ASR disagreement", disagreement=errors / len(ref) if ref else None)
    return result
