# PRISM Phase 1A · Member 1

Windows 11 Home Single Language, Intel i5-10210U, project CPython 3.11.18 venv. Branch `feature/content` started at `738f1b6`. No shared changes or foundation blockers.

## Implementation

- `prism/content/audio.py` checks WAV headers and duration before block decoding with SoundFile. It averages finite channels in float64, resamples only when needed with GCD-derived polyphase factors and limits peaks above unity. The shared source validator checks contiguous 16 kHz mono float32, 1–10 seconds and RMS ≥ −55 dBFS.
- `prism/content/api.py` exposes `transcribe(x)["text"]` for canonical arrays through 20 seconds. It consumes every segment, preserves case and punctuation and returns empty text for no segments. A lock protects lazy, retryable CPU int8 initialization. Two threads, one worker, English, beam 1, temperature 0, no VAD or previous-text conditioning.
- `prism/ui/layout.py` and `callbacks.py` use the existing pipeline and a Gradio session per browser. The raw transcript seeds an unverified editable draft once. Replacement invalidates the run and clears results. Voice, background and editing remain unavailable.
- `prism/content/requirements.txt` pins faster-whisper 1.2.1, ctranslate2 4.6.3 and psutil 7.2.2. Installed dependencies include av 18.1.1, tokenizers 0.23.3, onnxruntime 1.32.0 and huggingface-hub 2.8.0. Foundation pins stayed at NumPy 2.4.6, SciPy 1.17.1, SoundFile 0.14.0 and Gradio 6.34.0.

## Model integrity

`prism/content/fetch.py` installs Systran/faster-whisper-tiny.en revision `0d3d19a32d3338f10357c0889762bd8d64bbdeba` under ignored `.cache/content/<revision>/`. It streams only absent or damaged files and verifies SHA-256 before atomic replacement. Loading checks again and uses a local path only.

```text
config.json 14b1b421a90349bc551b881461426b561a874049cb9e4c4864f2ca384f6a7cc5
tokenizer.json 929c5252409436dce1b38a75d1abbcb5e132d170d8e324e4e04ed915fa2d22df
vocabulary.txt ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf
model.bin 1a5afae06a4db91c975c9a9d78be5cc110ee4ea022ad57d55492e4550e936b2a
```

## Reproduce from the repository root in PowerShell

```powershell
$p = ".\.venv\Scripts\python.exe"
& $p --version
& $p -m pip install -r requirements.txt
& $p -m pip install -r requirements-dev.txt
& $p -m pip install -r prism/content/requirements.txt
& $p -m pip check
& $p -m prism.content.fetch
$env:HF_HUB_OFFLINE = "1"
& $p scripts/preflight.py
& $p -m pytest -q tests/content
& $p -m pytest -q tests/contract
& $p -m pytest -q tests
& $p -m ruff check .
& $p -m ruff format --check .
git diff --check
git status --short
Get-ChildItem ..\prism-recordings\*.wav | Sort-Object Name | ForEach-Object {
    & $p -m prism.content.smoke --audio $_.FullName
}
& $p app.py
```

## Real offline inference

`prism/content/smoke.py` also accepts PRISM_AUDIO or prompts for a path. A repeat fetch verified the existing cache without network access. Each row below used a fresh process with HF_HUB_OFFLINE=1 and restricted network access. All five local recordings produced nonempty transcripts. No recordings or transcript text are included. Timings are seconds from perf_counter, including full decoding. Initialization includes imports and verification. Each process checked model identity across six calls. RTF uses the warm median divided by duration. RSS is the final sample in MiB, not peak memory.

| ID | Seconds | Samples | Init | First | Five warm runs | Median | RTF | RSS |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| R1 | 5.39731 | 86357 | 1.2408 | 0.7483 | 0.6463, 0.6002, 0.6213, 0.6091, 0.5947 | 0.6091 | 0.1129 | 189.3 |
| R2 | 4.82131 | 77141 | 1.1371 | 0.6678 | 0.6302, 0.6590, 0.6328, 0.6478, 0.7702 | 0.6478 | 0.1344 | 183.7 |
| R3 | 6.18669 | 98987 | 1.4189 | 1.1586 | 0.8623, 0.7736, 1.1285, 1.0190, 0.7627 | 0.8623 | 0.1394 | 183.1 |
| R4 | 6.14400 | 98304 | 1.5821 | 0.7862 | 1.1684, 0.9045, 0.7355, 0.7603, 1.0266 | 0.9045 | 0.1472 | 182.6 |
| R5 | 6.57069 | 105131 | 1.1610 | 0.7221 | 0.7034, 0.7821, 0.9539, 1.3160, 1.3968 | 0.9539 | 0.1452 | 182.6 |

## Verification

- Baseline 55 passed. The first sandbox baseline stalled and was stopped after a successful separate run. Sandbox DNS blocked initial downloads. Approved network retries succeeded. All three installs, pip check, preflight, fetch and local app launch passed.
- Added `tests/content/test_audio.py`, `test_asr.py` and `test_ui_content.py`. The first suite rejected an incorrectly calibrated quiet test signal. Corrected its RMS and added a just-below-threshold rejection. Final results were 33 content, 23 contract and 84 total passed, including all original tests. No skips or failures. Ruff lint and format passed across 55 Python files. Git diff whitespace check passed.
- Headless Chrome on localhost loaded four real WAVs successively, exposed both players, advanced playback, displayed distinct transcripts, accepted draft edits and cleared both fields on replacement and removal. Page width matched 1250 and 390 px viewports. An isolated empty cache showed the fetch command. A rapid replacement initially missed the next Analyse click. Allowing multiple clicks with concurrency limited to one fixed it. The retest showed only the replacement transcript, retained the edited draft on repeat analysis and reset A and B pitch independently. Handler tests also cover session isolation and stale publication.
- The user manually verified the physical microphone workflow and confirmed it passed. Local testing used Windows. Mobile testing used a simulated viewport. ASR accuracy was not scored.
- Foundation CI installs `requirements-dev.txt` and runs the offline tests without model weights. Real transcription and the smoke benchmark require the additional content install and fetch steps above.
