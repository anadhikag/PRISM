# Phase 2A.2 · Local Gradio workstation

**Verdict** — End-to-end local operation verified. The three timed warm room comparisons met the provisional budget. Noise latency and limited system memory remain demonstration risks.

Branch `integration/phase2` at local checkpoint `a037d448e212dfb3faa494a5479ba214dda38704` (six reviewed Phase 2A.1 files, parent b1485d2). Application changes are a separate uncommitted review. See [CPU environment, model hashes and cache setup](phase2a1_integration.md). No changes to model selection, training, held-out data or historical reports.

## Run locally

From the integration worktree with the populated cache and existing Windows x64 Python 3.11.18 environment, run in PowerShell.

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:GRADIO_SERVER_NAME = "127.0.0.1"
$env:GRADIO_SERVER_PORT = "7860"
.\.venv\Scripts\python.exe app.py
```

Visit http://127.0.0.1:7860, choose a consented 1–10 s WAV, play it and select Analyse. Check the source cards, edit the draft if needed and confirm only a verified reference. Generate the default bedroom and cathedral pair. Open Research results and export to prepare a ZIP. Use Ctrl+C to stop the local server. Sharing stays off.

## Application behavior

* The existing Gradio layout uses production Modules and a session-local Take. Source replacement runs canonical ingestion, creates an immutable copy and clears analysis, reference, recordings, jobs and download state. The queued analysis receives the accepted run ID. Analysis and generation share a CPU concurrency limit of one. Models remain lazy and process-cached.
* A nonqueued callback snapshots frozen settings and a unique ticket before inference. Each session has separate A and B jobs keyed to the source run. Changing or resetting one side discards its job and output even when values later match. Publication checks the job and Session.publish checks the run. Source replacement discards both. The short state lock excludes inference.
* The UI uses pipeline.generate with controlled analysis enabled. Both variants start independently from the immutable source. Pitch is validated for waveform contract and length before room then noise. The complete float WAV goes to playback and export. Only the first N samples reach the four independent analyzers. Legacy direct callers retain full-clip analysis by default. No presets reach estimate.
* The UI isolates analyzer failures and logs stage and exception class without audio or text. Missing measurements remain null. Missing pitch blocks a nonzero edit. Failed renders have no playback or WAV. A failed side leaves the other side usable. The source contour uses 10 ms WORLD frames with separate SVG segments across gaps.
* The same measurement functions supply comparison and JSON. The table includes scalar ECAPA cosine, median F0, signed semitone drift, energy, analysed and playback durations, experimental emotion and estimated room. Absolute drift is also exported. Reference edits rescore existing transcripts. Unconfirmed variants use source ASR disagreement with null WER. Confirmed scoring retains word alignments, edit counts and secondary number normalization.
* Comparison modes use effective settings. SNR is irrelevant if either side lacks noise. Equal settings are identical, a single effective change with fixed seed is controlled, and other edits are exploratory. Incomplete runs retain available evidence.
* Schema 2.0 includes source run and clip IDs, generation IDs, model identities, settings, seed, stage seconds, warning labels, reference provenance, comparison mode and factors, both lengths and exact WAV SHA-256. The ZIP is constructed from session state with strict JSON. No model calls on export. Speaker vectors stay in memory. User downloads contain audio and text and must remain private. Gradio media may remain in its temporary cache until cleanup.

## Real browser results

Local headless Chrome via Playwright on Windows 11, i5-10210U, 8 GB. Actual app.py on loopback, original verified caches, base.en INT8 with two threads and one worker. Used two consented personal recordings, no held-out inputs. One initial cold trial cleared the input during analysis. The warmed retry succeeded. After switching analysis to the accepted run ID, a new server passed the cold trial after original playback. The initial failure's exact cause was not isolated.

For the main take, analysis always used 86,357 samples at 16 kHz (5.3973125 s). Noise used the same bedroom, seed 42 and 15 dB. Pitch used dry, no noise. Values rounded.

| Clip | Full samples | Playback s | Hz | Drift st | Cosine | dBFS | Estimated |
|---|---:|---:|---:|---:|---:|---:|---|
| Source | 86357 | 5.397 | 222.015 | — | — | −36.681 | dry |
| Bedroom | 91956 | 5.747 | 218.602 | −0.268 | 0.923 | −36.706 | short |
| Cathedral | 124756 | 7.797 | 222.151 | +0.011 | 0.882 | −36.794 | long |
| Traffic | 91956 | 5.747 | 221.377 | −0.050 | 0.795 | −36.576 | short |
| Forest | 91956 | 5.747 | 219.634 | −0.187 | 0.824 | −36.568 | short |
| Dry zero | 86357 | 5.397 | 222.015 | 0.000 | 1.000 | −36.681 | dry |
| Dry +2 | 86357 | 5.397 | 247.486 | +1.880 | 0.810 | −35.850 | dry |

Every clip returned ASR and the provisional lambda 0.1 model predicted angry throughout. No psychological interpretation. Scene, SNR and RT60 remained null. Automated confirmation of the ASR draft exercised reference scoring and persistence, without an independently verified human transcript. No accuracy claim or personal WER benchmark.

Chrome played the original and both room outputs. Each comparison indicated the correct controlled factor. Downloaded and independently opened all three complete ZIPs. Verified exact members source.wav, A.wav, B.wav and report.json, SHA-256, 16 kHz, lengths, durations, strict parsing, canonical source equality, displayed scores and rounded measurements, and absence of vector, private path and credential markers. Checked the player blob PCM hashes against exported float samples for all three sets. Both noise recordings differed from quiet bedroom and each other. Dry zero matched source exactly.

A separate browser run verified independent reset and link removal, changing A then changing it back mid-generation with only B accepted, resetting B mid-generation with only A accepted, replacement while processing, subsequent analysis, two independent browser contexts with distinct transcripts, and source removal. Desktop 1280 px and mobile 390 px layouts worked. Mobile document width was 390 px and playback advanced. No change in scroll position from generation start to completion in the measured runs. Screenshots remain in ignored local storage. Physical microphone hardware was not exercised.

## Timing and resources

Measured launch to listening socket 9.622 s. First user analysis 10.703 s and initial room generation 5.759 s. Timed browser actions through visible results including queueing. Full warm runs include a fresh Analyse and Generate action, confirmation checks and browser overhead. No reuse of previous measurements.

| Room run | Analyse s | Generate s | Complete s |
|---|---:|---:|---:|
| 1 | 3.558 | 8.844 | 12.453 |
| 2 | 4.517 | 6.115 | 10.660 |
| 3 | 2.982 | 9.814 | 13.453 |

Median 12.453 s, maximum 13.453 s. Separate noise generation took 38.602 s and pitch generation 6.515 s. ZIP preparation took 0.294 / 0.563 / 0.601 s for rooms / noise / pitch. Elapsed through browser download event was 0.617 / 0.871 / 0.952 s respectively.

Sampled the serving Python process and host RAM approximately every 150 ms during the successful browser runs. Peak sampled RSS 889.9 MiB, minimum system available 590.3 MiB, final sample 1173.5 MiB available. Browser memory is outside server RSS. Transient peaks may be missed. A shared, memory-constrained host can produce substantial variability. No specific cause established for the slow noise generation.

## Verification

| Command | Result |
|---|---|
| python -m pip check | No broken requirements |
| python scripts/preflight.py | Ready |
| python -m pytest -q -rs tests/integration | 14 passed |
| python -m pytest -q -rs | 225 passed, 1 skipped, 8 deselected |
| python -m pytest -q tests/voice -m model | 5 passed, 52 deselected, 3 warnings |
| python -m ruff check . | Passed |
| python -m ruff format --check . | 102 files passed |
| git diff --check and git status --short | Clean whitespace, review changes only |

The acoustic skip concerns optional source-tree bundle seeding. Real cache inference passed. Default exclusions are five model and three slow tests. SpeechBrain warned about deprecated torchaudio backends and AMP custom_fwd. Synthetic test fixtures remain offline. The browser run exercised the actual integrated pipeline instead of repeating Phase 2A.1 benchmarks.

## Phase 2A.3 follow-up

Repeat rapid cold uploads and noisy trials under measured host load before relying on live timing. Check physical microphone capture and additional browser devices. Keep execution serialized. Review the visual layout separately. Preserve the existing research caveats on emotion reliability, augmentation, actor exposure, noise seed policy, replacement-track crossfades and redistribution rights. No public release or deployment in this phase.
