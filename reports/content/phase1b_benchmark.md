# PRISM Phase 1B.1 · English ASR validation

**Phase 1B.1 recommendation — base.en.** It saved two errors on 146 words, one on each of two different recordings. Its estimated five-second median was 2.703 s, below the 4 s limit. The extra accuracy cost about 1.36 s of observed median latency and 36.6 MiB of sampled RSS. The application used tiny.en during this benchmark. [Phase 1B.2](phase1b.md) adopted base.en as the default after review.

## Paired CPU results

| Measure | tiny.en | base.en |
|---|---:|---:|
| Valid / failed | 10 / 0 | 10 / 0 |
| Hits / substitutions / deletions / insertions | 138 / 8 / 0 / 1 | 141 / 5 / 0 / 2 |
| Primary corpus WER | 9/146 = 6.16% | 7/146 = 4.79% |
| Secondary number-normalized corpus WER | 9/146 = 6.16% | 7/146 = 4.79% |
| Initialization, s | 9.431 | 3.566 |
| Measured median warm decode, s | 1.316 | 2.675 |
| Median real-time factor | 0.2651 | 0.5405 |
| Estimated median for 5 s, s | 1.326 | 2.703 |
| Highest post-clip RSS sample, MiB | 126.55 | 163.15 |
| Clips with differing repeat text | 0 | 0 |

Each model column below gives substitutions/deletions/insertions and the measured median in seconds. The row order is the fixed inference order.

| Validation utterance | Audio s | Words | tiny.en S/D/I | tiny s | base.en S/D/I | base s |
|---|---:|---:|---|---:|---|---:|
| 3576-138058-0013 | 4.715 | 13 | 1/0/0 | 1.512 | 1/0/0 | 2.612 |
| 3752-4943-0010 | 5.080 | 15 | 2/0/0 | 1.397 | 1/0/0 | 2.271 |
| 3853-163249-0023 | 4.980 | 15 | 0/0/0 | 1.432 | 0/0/0 | 2.543 |
| 5338-284437-0017 | 5.010 | 14 | 1/0/0 | 1.443 | 1/0/0 | 5.965 |
| 5536-43359-0012 | 4.815 | 17 | 0/0/0 | 1.262 | 0/0/0 | 6.888 |
| 5694-64025-0015 | 5.065 | 15 | 0/0/0 | 1.212 | 0/0/0 | 3.102 |
| 5895-34622-0018 | 4.980 | 11 | 1/0/0 | 1.247 | 0/0/0 | 2.613 |
| 6241-66616-0016 | 5.050 | 15 | 0/0/0 | 1.339 | 0/0/0 | 2.667 |
| 3576-138058-0012 | 5.480 | 18 | 3/0/1 | 1.123 | 2/0/2 | 2.683 |
| 3752-4943-0020 | 4.875 | 13 | 0/0/0 | 1.292 | 0/0/0 | 2.695 |

Base preserved “reverence” where tiny returned “reference” and “partitioned” where tiny returned “partition”. Both changed “daren't” to “don't”. Both struggled with “Sancho” and “Coralie”. The Don Quixote clip accounts for four errors per model and none of the difference. Error totals tied on eight clips. These ten short, clean read-speech clips support a local decision only. They cannot establish statistical significance, microphone performance or generalization.

Two consecutive base clips exceeded four seconds at the median, including a 9.662 s individual run. Tiny met the threshold on every clip. Host load and filesystem caching were uncontrolled. The model order was fixed and initialization was measured once each, so the initialization difference should not be treated as a stable speed advantage.

## Dataset and selection

[LibriSpeech ASR corpus, OpenSLR 12](https://www.openslr.org/12/), Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). User-supplied dev-clean.tar.gz, 337,926,286 bytes. SHA-256 `76f87d090650617fca0cac8f88b9416e0ebf80350acb97b343a85fa903728ab3`. Derived metadata, scores and short normalized error examples only.

Numeric speaker ordering from Round 2 page 6 gave 40 distinct speakers in three disjoint groups.

- Train (24) — 84, 174, 251, 422, 652, 777, 1272, 1462, 1673, 1919, 1988, 1993, 2035, 2078, 2086, 2277, 2412, 2428, 2803, 2902, 3000, 3081, 3170, 3536
- Validation (8) — 3576, 3752, 3853, 5338, 5536, 5694, 5895, 6241
- Held out (8) — 6295, 6313, 6319, 6345, 7850, 7976, 8297, 8842

Index paths before opening validation members. No archive extraction, training, held-out transcript parsing or held-out inference. Validate speaker/chapter paths, one-to-one validation references and mono 16 kHz FLAC metadata. Keep durations of 1–10 s inclusive. Within each validation speaker rank 3–8 s first, then absolute frame distance from 80,000, then numeric chapter and utterance. Cycle through ascending speakers, taking the next ranked clip from each nonempty queue until ten. Save the selection before loading either model. Both workers receive the same bytes and dataset references.

[Speaker IDs](speaker_splits.json) · [Selection and original FLAC hashes](asr_validation_manifest.csv) · [Individual timings and counts](asr_benchmark.csv) · [Aggregates](asr_summary.json)

## Evaluation policy

`prism.content.scoring.score` retains raw inputs. Primary `en-nfc-words-v1` uses Unicode NFC, lowercase and straight apostrophes for ‘, ’ and ʼ. Keep internal apostrophes between word characters without expanding contractions. Separate at other punctuation, symbols, underscores and hyphens, collapse whitespace and trim. Keep letters and numbers. No spelling or semantic corrections. “six” and “6” differ.

Secondary `en-isolated-0-9-v1` additionally maps one ASCII digit to its English cardinal before punctuation splitting. It must start at the beginning or after whitespace and end at whitespace or end of text, optionally followed by one of . ! ? , ; before that boundary. No homophone rules, multi-digit conversion or parsing of dates, times, money, identifiers or decimals. Attached forms like $6, 6:30 and 6.5 are excluded. An isolated digit in a longer phrase can still match regardless of context. This diagnostic never affects selection.

Only nonempty normalized confirmed human or dataset references authorize WER. Sum substitutions, deletions and insertions across first measured hypotheses and divide by total reference tokens, independently for each policy. A successful empty hypothesis deletes every word. Missing inference yields null. For absent, ASR-seeded or edited unconfirmed drafts, A/B targets use **ASR disagreement** = (S + D + I) / normalized source ASR words. WER stays null. Empty source gives a null ratio. Source itself has no disagreement score. Neither ratio is capped. Jiwer supplies both counts and half-open alignment spans against the normalized baseline and hypothesis. A second difflib alignment could assign repeated words differently, so it is omitted.

## Execution and integrity

Windows 11, build 26300, Intel Core i5-10210U, 8 GB RAM, Python 3.11.18. Faster-Whisper 1.2.1, CTranslate2 4.6.3, psutil 7.2.2, jiwer 4.0.0, RapidFuzz 4.0.1, NumPy 2.4.6, SciPy 1.17.1, SoundFile 0.14.0, Gradio 6.34.0.

Fresh spawned worker per model, tiny then base. Initialization includes SHA-256 verification, lazy Faster-Whisper import and local model loading. CPU INT8, two threads, one worker, English, beam 1, temperature 0.0, VAD and previous-text conditioning disabled. Decode the first clip once for warm-up and discard it. For each clip decode FLAC to canonical float32 and validate before timing. Time three complete production decodes with perf_counter through segment exhaustion and text joining. Score run one only. Compare all three raw texts. No cached transcripts or end-to-end latency measurement. Sample worker RSS after each clip with psutil. The maximum sample does not measure peak allocation.

Take each clip's median warm seconds and divide by audio seconds for RTF. Report medians across clips and estimate five-second latency as median of 5 × RTF. Require both runs complete. Choose lowest primary corpus WER among estimates strictly below 4 s, preferring tiny on ties. If neither qualifies, keep tiny provisionally and flag the miss.

| Artifact | SHA-256 or pinned revision |
|---|---|
| Systran/faster-whisper-tiny.en | `0d3d19a32d3338f10357c0889762bd8d64bbdeba` |
| tiny config.json | `14b1b421a90349bc551b881461426b561a874049cb9e4c4864f2ca384f6a7cc5` |
| tiny model.bin | `1a5afae06a4db91c975c9a9d78be5cc110ee4ea022ad57d55492e4550e936b2a` |
| Systran/faster-whisper-base.en | `3d3d5dee26484f91867d81cb899cfcf72b96be6c` |
| base config.json | `f3bc3821e9fc76a27bae538e11ae5b677dcdd352b4600429ce7951d398569aeb` |
| base model.bin | `2a166925539a16005f14ff328359f9b9adb9dc4fb631bb3b227526862e93e2ef` |
| both tokenizer.json | `929c5252409436dce1b38a75d1abbcb5e132d170d8e324e4e04ed915fa2d22df` |
| both vocabulary.txt | `ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf` |

## Reproduction

Run in the project Python 3.11 environment from the repository root. The dataset argument also accepts an external extracted LibriSpeech/dev-clean directory. The CLI regenerates the four machine-readable files. The Markdown records this run.

```powershell
python -m pip install -r requirements-dev.txt -r prism/content/requirements.txt
python -m pip check
python -m prism.content.fetch --model tiny.en
python -m prism.content.fetch --model base.en
$env:HF_HUB_OFFLINE = "1"
$env:GRADIO_ANALYTICS_ENABLED = "False"
python scripts/preflight.py
python -m pytest -q tests/content
python -m pytest -q tests/contract
python -m pytest -q tests
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
python -m prism.content.benchmark --dataset "../prism-data/dev-clean.tar.gz"
$env:PRISM_ASR_MODEL = "tiny.en"
python -m prism.content.smoke --audio $env:PRISM_AUDIO
Remove-Item Env:PRISM_ASR_MODEL
git diff --check
git status --short
```

Set PRISM_AUDIO to a consented local WAV for the independent smoke check. Foundation-only CI lacks the module requirements and skips jiwer-dependent tests. Install the content pins to exercise all scoring and paired benchmark tests.

## Local verification

The original suite passed 84 tests on retry after a stalled sandbox run. Sandbox DNS blocked initial dependency and model requests. Network retries succeeded. A truncated pip output pipe was resolved by repeating the full installation quietly. Five new alignment assertions initially compared insertion and deletion counts in reversed order. Switching the tests to named counts fixed the failures. A Ruff loop binding warning was also fixed.

Final Windows checks passed with 68 content tests, 23 contract tests and 119 total in each full run, zero skips or failures. Preflight, pip check, Ruff lint and format, model verification and git diff whitespace checks passed. A second archive preparation matched all ten IDs, durations and hashes. Independent CSV calculations reproduced both primary WERs and latency medians.

The existing tiny.en smoke test reused the model across six decodes of a consented 5.397 s WAV. Five warm runs gave a 1.366 s median and the final RSS sample was 185.3 MiB. The real Gradio callback returned the same nonempty transcript and draft, then cleared state on reset. No browser, microphone or Linux rerun was performed in this phase.
