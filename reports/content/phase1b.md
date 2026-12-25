# Phase 1B · Content, confirmation and evidence

## Decision and scope

The approved [validation benchmark](phase1b_benchmark.md) found 7/146 primary errors for base.en and 9/146 for tiny.en. Both estimated five-second medians passed the four-second threshold. Base.en is now the application and fetch CLI default. The benchmark files remain the Phase 1B.1 measurements. The production workstation supports source-only experiments. Real voice and room generation, speaker analysis and cross-module integration remain pending.

Set `PRISM_ASR_MODEL` before startup to `tiny.en` or `base.en`. Restart to change models. Each process loads one verified local model lazily, with no inference downloads or fallback. A missing file reports the explicit fetch command. Existing revision directories and the Python transcribe(x) contract are preserved.

| Model | Pinned Systran/faster-whisper revision |
|---|---|
| base.en | 3d3d5dee26484f91867d81cb899cfcf72b96be6c |
| tiny.en | 0d3d19a32d3338f10357c0889762bd8d64bbdeba |

CPU INT8, two threads, one worker, English, beam 1, temperature 0, VAD off and previous-text conditioning off. The UI displays the selected model. Successful production ASR records its model metadata separately from the transcript.

## Interaction and comparison

A foundation Session owns each take. Replacement rotates the run ID and clears derived state. Analysis uses a captured source and drops late results. A first successful recognition seeds an unverified draft unless the user has already edited it. Confirmation requires at least one normalized word and works on unchanged text. Editing invalidates confirmation. Reanalysis preserves reviewed text. Confirmation and editing consume existing inference results.

The same Phase 1B.1 scorer drives the display and JSON. Confirmed reference text scores source, A and B independently. WER is (substitutions + deletions + insertions) / reference words. The UI shows percentages, including values above 100%, and displays the separate number-normalized score when different. Without confirmation the source has no score. Available variants use directional ASR disagreement against source ASR. Missing recognition and a successful empty string remain distinct. Multiple changed controls trigger a descriptive-only warning.

The normalized comparison uses jiwer's half-open spans. Unchanged words render plainly, substitutions use an amber arrow, deletions a red minus and strike, insertions a teal plus and underline. Tokens and variant transcripts are HTML escaped. The original source text remains in its own read-only control.

## Evidence schema 1.0

Prepare evidence ZIP creates a unique PRISM_<random hex>.zip in memory for the active session. A browser download link carries its bytes, with no shared export directory or permanent server-side ZIP. Changing inputs clears the displayed link. A locally saved copy remains under the user's control. Audio completeness describes recordings independently of analysis success.

Example structure for a source-only run, with nested fields abbreviated

```json
{
  "schema_version": "1.0",
  "sample_rate": 16000,
  "completeness": "source-only",
  "available": ["source"],
  "missing": ["A", "B"],
  "reference": {"provenance": "asr", "confirmed": false},
  "clips": {
    "source": {"available": true, "filename": "source.wav"},
    "A": {"available": false, "filename": null},
    "B": {"available": false, "filename": null}
  }
}
```

- Run fields also include run_id, created_utc and warnings. The reference includes editable text, policy and number_policy.
- Clip fields identify the clip, WAV filename, exact byte SHA-256, sample count and duration in seconds. Each WAV is uncompressed mono IEEE float32 at 16 kHz. The writer decodes it and checks canonical sample bytes before adding it to the ZIP.
- Requested settings include pitch in semitones, room, noise, SNR in dB and seed. Separate measured fields allow F0 in Hz, RMS dBFS, duration, emotion, room, scene, SNR, RT60, cosine and pitch drift when supplied. Missing measurements are null. Speaker vectors, pitch tracks, raw exception messages and local paths are excluded.
- Analysis availability, elapsed analysis seconds, ASR availability, transcript, model metadata and stage warnings are separate. Evaluation contains mode, normalization identifiers, normalized text, word counts, hits, error counts and token alignment. WER, number_wer and disagreement are unrounded ratios. JSON rejects nonfinite numbers.

## Real offline inference

Windows, Python 3.11.18, existing CPU environment. On a consented 5.397 s WAV the default smoke test reported 26.095 s initialization including verification and imports, 3.974 s first decode, 3.126 s median of five warm decodes and 193.8 MiB final sampled RSS. Model identity was stable across all six calls.

Each model also ran in a separate fresh offline process on the five consented recordings. Single decode seconds in recording order, excluding initialization

| Model | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| base.en | 4.199 | 2.769 | 2.758 | 3.044 | 3.471 |
| tiny.en | 8.997 | 2.018 | 2.024 | 1.612 | 1.685 |

All ten results were nonempty. Normalized texts matched on recordings 1, 3 and 5. Phase 1A retained no personal transcripts, so tiny was run again. No accuracy claims follow from this check. Host load was uncontrolled.

## Reproduction

From the repository root in the activated project environment, with two consented WAV paths supplied through environment variables

```powershell
python --version
python -m pip install -r requirements-dev.txt -r prism/content/requirements.txt
python -m pip check
python -m prism.content.fetch --model tiny.en
python -m prism.content.fetch --model base.en
$env:HF_HUB_OFFLINE="1"
$env:GRADIO_ANALYTICS_ENABLED="False"
python scripts/preflight.py
python -m pytest -q tests/content
python -m pytest -q tests/contract
python -m pytest -q tests
python -m ruff check .
python -m ruff format --check .
$env:PRISM_ASR_MODEL="tiny.en"
python -m prism.content.smoke --audio $env:PRISM_AUDIO
$env:PRISM_ASR_MODEL="base.en"
python -m prism.content.smoke --audio $env:PRISM_AUDIO
git diff --check
git status --short
$env:GRADIO_SERVER_PORT="7863"
python app.py
```

For the optional browser check in a second terminal with Chrome and Playwright available, run
`python -m tests.content.browser_smoke http://127.0.0.1:7863 $env:PRISM_AUDIO $env:PRISM_SECOND_AUDIO`.

## Verification results

### Browser and real source-only download

Launched python app.py on localhost with the cached base model and HF_HUB_OFFLINE=1. Used the existing optional Playwright installation under .tools/qa with headless Chrome. The first attempt found that Gradio's input listener missed the first filled edit. A diagnostic reproduced it. Switched to the change listener and reran the entire browser workflow successfully.

- Desktop at 1250 x 900 loaded a real WAV, produced nonempty raw text and an identical unverified draft, and withheld WER. Adding a word, confirming and checking a deletion highlight passed. A second edit cleared confirmation and the old WER. Reconfirmation enabled the updated comparison.
- Downloaded a source-only ZIP through the browser. Reopened it independently with ZipFile. Its only entries were source.wav and report.json. Verified both missing variants, the pinned base revision, matching raw and confirmed text, and WER agreement at the displayed precision. Recomputed SHA-256 on the WAV entry and checked all 86,357 decoded float32 samples byte for byte against the preprocessed input at 16 kHz. Personal text, audio and identifying hashes are omitted from this report.
- Reanalysis cleared the old link and preserved the confirmed draft and score. A second browser context at 390 x 820 started empty, analysed a different WAV, confirmed its unchanged draft and displayed 0.00% WER. The desktop draft and download remained independent. Neither tested viewport had horizontal page overflow.
- Replacement cleared both text fields, confirmation, score and link. Rapid replacement 350 ms after clicking Analyse rejected stale output. Analysing the replacement and clearing the source passed.

### Automated tests and limits

The content suite passed 87 tests, contracts passed 23 and the full tests directory passed 138, including the original 119. No skips or failures. Preflight and pip check passed. One initial Ruff formatting mismatch in fetch.py was corrected. Ruff lint, format and git diff whitespace checks passed. Only Member 1 paths changed. No new runtime dependencies beyond the approved Phase 1B.1 pins.

Injected test modules exercised foundation generation and publication, directional disagreement and independent WER against one reference. Source-only, partial and complete ZIP checks covered WAV subtype, exact samples, hashes, strict JSON, warning sanitization, null measurements and vector exclusion. Complete A/B evidence is synthetic only. The live app exposes no doubles and keeps editing unavailable. Actual generated variants, module-specific timings, speaker and pitch comparisons await teammate integration. Browser testing used file uploads and a simulated mobile viewport. No physical microphone, mobile hardware, Linux or remote CI rerun was performed.
