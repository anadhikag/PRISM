# Day 3 handoff · Member 1

**Ready for Day 4 content integration.** Member 1 validates and canonicalizes WAVs, transcribes speech offline, scores word changes against a reviewed reference or source ASR, and exports evidence linked to the current session. No unresolved core content blocker found. Real voice and acoustics remain disconnected.

Tested on Windows 11, CPython 3.11.18, branch `feature/content` at `91676be8b5e4857b178b2d4d9766a291b3631b22`. Baseline 138 passed. Final verification includes the uncommitted comparison display, shared report field extraction, profiling tools and test changes in this working tree. Checkout of the commit alone reproduces the baseline. Linux is a target with historical CI only in this review.

## Install and verify

From the repository root in PowerShell, use an available Python 3.11 interpreter. This run used the project's 3.11 executable to create a separate venv without system packages. No development packages were installed into the working venv.

```powershell
$d = Join-Path $env:TEMP ("prism-" + [guid]::NewGuid())
.\.venv\Scripts\python.exe -m venv $d
$env:Path = "$d\Scripts;$env:Path"
python --version
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
python -m pip install -r prism/content/requirements.txt
python -m pip check
python -m prism.content.fetch --model base.en
python -m prism.content.fetch --model tiny.en
$env:HF_HUB_OFFLINE = "1"
$env:GRADIO_ANALYTICS_ENABLED = "False"
$env:PRISM_ASR_MODEL = "base.en"
python scripts/preflight.py
python -m pytest -q tests/content
python -m pytest -q tests/contract
python -m pytest -q tests
python -m ruff check .
python -m ruff format --check .
git diff --check
git status --short
$env:PRISM_AUDIO = "..\prism-recordings\sample_01.wav"
python -m prism.content.smoke --audio $env:PRISM_AUDIO
$env:PRISM_ASR_MODEL = "tiny.en"
python -m prism.content.smoke --audio $env:PRISM_AUDIO
$env:PRISM_ASR_MODEL = "base.en"
$env:GRADIO_SERVER_NAME = "127.0.0.1"
$env:GRADIO_SERVER_PORT = "7876"
python app.py
```

On a new host substitute `py -3.11 -m venv $d` for the venv creation line. Supply a consented local WAV. Smoke prints text locally, so exclude its output from shared logs. Fetch explicitly downloads only absent or damaged artifacts. Skip fetch for an already verified cache. Tiny is optional outside paired checks. This run reused both caches. Inference is local-only and never falls back. Set the model before launch and restart to change it.

Direct pins are gradio 6.34.0, numpy 2.4.6, scipy 1.17.1, soundfile 0.14.0, pytest 9.2.0, ruff 0.17.8, faster-whisper 1.2.1, ctranslate2 4.6.3, psutil 7.2.2, jiwer 4.0.0 and rapidfuzz 4.0.1. [Exact clean Windows inventory](phase1c_windows.txt) includes transitive dependencies. No missing runtime requirement or pip conflict observed. Browser automation uses separate optional Chrome and Playwright tooling, outside these pins.

## Model identity and integrity

CPU INT8, two threads, one worker, English, beam 1, temperature 0, VAD and previous-text conditioning off. The first successful load verifies all four files in `.cache/content/<revision>/` and constructs one model under a process lock. Later calls reuse it.

|Repository|Immutable revision|
|---|---|
|Systran/faster-whisper-base.en (default)|`3d3d5dee26484f91867d81cb899cfcf72b96be6c`|
|Systran/faster-whisper-tiny.en|`0d3d19a32d3338f10357c0889762bd8d64bbdeba`|

|Artifact|SHA-256|
|---|---|
|Both tokenizer.json|`929c5252409436dce1b38a75d1abbcb5e132d170d8e324e4e04ed915fa2d22df`|
|Both vocabulary.txt|`ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf`|
|Base config.json|`f3bc3821e9fc76a27bae538e11ae5b677dcdd352b4600429ce7951d398569aeb`|
|Base model.bin|`2a166925539a16005f14ff328359f9b9adb9dc4fb631bb3b227526862e93e2ef`|
|Tiny config.json|`14b1b421a90349bc551b881461426b561a874049cb9e4c4864f2ca384f6a7cc5`|
|Tiny model.bin|`1a5afae06a4db91c975c9a9d78be5cc110ee4ea022ad57d55492e4550e936b2a`|

## Interface

```python
import os
from prism.content.audio import load_wav
from prism.content.api import transcribe

x = load_wav(os.environ["PRISM_AUDIO"])
result = transcribe(x)
text = result["text"]
```

Source WAV, WAVEX or RF64 must decode completely, run 1–10 seconds inclusive and reach −55 dBFS RMS after conversion. Average channels in float64, resample to 16 kHz and limit only peaks above unity. Analysis accepts 1–320,000 finite contiguous mono float32 samples of shape (N,) in [−1, 1], including rendered tails. Arrays have no rate metadata. Preserve the original. Invalid input raises ValueError. Missing or corrupt weights raise contracts.MissingWeights (RuntimeError) with a fetch command. Other failures propagate. The only output field is `{"text": str}` with stripped segments joined in order. Empty text is successful recognition with no words. Missing analysis stays null.

Explicit confirmation of at least one normalized word binds a draft to its take. Editing revokes confirmation, reanalysis preserves reviewed text, and replacement rotates run ID. Dataset references are trusted separately. Primary en-nfc-words-v1 lowercases NFC text, preserves internal apostrophes and separates other punctuation. Jiwer alignment drives both HTML and JSON. WER = (S+D+I)/reference words and can exceed 100%. Secondary en-isolated-0-9-v1 expands isolated unsigned digits only. Without confirmation, variant disagreement uses source ASR as denominator and WER stays null. Missing or empty baselines cannot supply a rate.

ZIP schema 1.0 includes report.json and available source.wav, A.wav and B.wav only. Strict JSON records UTC, run ID, sample rate, completeness, available/missing IDs, warnings and reference provenance. Each clip records exact float WAV SHA-256, sample count and duration, requested settings including seed, analysis availability and timing, transcript, ASR metadata when known, measured scalars, sanitized warnings, scores and half-open token spans. Rates are fractions. Vectors and pitch tracks stay out of the ZIP. Downloads contain speech and text. Treat them as private.

## Verification evidence

- Clean 3.11 install and pip check passed. Preflight, 92 content, 31 contract, 151 total, Ruff lint and format passed. No pytest skips. The sandbox stalled on baseline pytest and failed venv ensurepip. Both succeeded on host retry. No remote CI or hardware microphone rerun.
- Real offline R1, 86,357 samples (5.397 s), nonempty text and stable model identity across six calls in each fresh process. Seconds for init / first / median of five warm calls were clean base 1.607 / 1.929 / 1.553, clean tiny 1.256 / 0.868 / 0.807 and development base 2.117 / 1.844 / 1.742. No private accuracy claim.
- Clean server plus separate headless browser client passed desktop and simulated mobile analysis, draft edits, highlights, confirmation, download and sample verification, reanalysis, replacement and removal. Development server passed ten cycles and overlapping two-context checks. Real ZIPs were source-only. The eight synthetic contract cases cover full availability, content only, missing voice, missing acoustics, missing ASR, one failed variant, one failed style call and unavailable predictions. They exercise 12 s and 20 s tails, null frames and scalar measurements.
- [Phase 1C measurements](phase1c_validation.md) give median fresh init 1.301 s tiny and 1.677 s base, variable imports and integrity reads, and base warm medians 2.188 / 1.630 / 1.912 s at 1 / 2 / 4 threads. App sampled RSS went from 195.9 to 308.1 MiB after ten cycles. Keep base for its [validation result](phase1b_benchmark.md), 7/146 vs 9/146 errors. This small clean speech set cannot establish broader accuracy or combined runtime.

To repeat profiling, stop the app, then run `python -m tests.content.profile_cpu ../prism-data/dev-clean.tar.gz`. This leaves approved evidence intact. For server RSS, use `python -u -m tests.content.profile_app` instead of app.py. In a separate QA shell with Chrome and Playwright available, run the following with two different consented recordings.

```powershell
python -m tests.content.browser_smoke http://127.0.0.1:7876 ../prism-recordings/sample_01.wav ../prism-recordings/sample_02.wav --repeat
python -m tests.content.browser_smoke http://127.0.0.1:7876 ../prism-recordings/sample_01.wav ../prism-recordings/sample_02.wav
```

## Day 4 gates

Resolve the combined CPU dependencies. Inject the actual operations and connect generation, source factor cards, contour and players. Modify then render each original independently, room before noise. Analyze each output separately. Store native cosine and pitch drift after publishing variants because publish clears comparisons. Record per-clip model revisions and timings. Validate exact bypass, one changed control, fixed seed, tails and equal-length crops. An expected missing asset must use MissingWeights. Unexpected exceptions currently abort analysis and must remain visible.

Two shared boundaries need attention. Session.publish checks source run ID only. A settings change within a take can let an old pending render repopulate a cleared slot. Compare a per-slot generation counter captured before work under the session guard before publishing. Pipeline validates modify output as audio but does not enforce same length. Add a length equality check immediately after modify during integration. No frozen files changed. Recheck stale work, media retention and access controls on the target host before exposing uploads. Measure combined latency and memory separately.
