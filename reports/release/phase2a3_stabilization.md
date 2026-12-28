# Phase 2A.3 stabilization

Local stabilization passed with remaining timing and repeatability risks. Proceed to research correction. Keep final integration and deployment gated.

## Foundation CI

[Ubuntu log](https://github.com/anadhikag/PRISM/actions/runs/51969487886/job/160680876909) and fresh isolated Windows Python 3.11 reproduction agreed. The lazy import in prism/content/scoring.py raised ModuleNotFoundError for jiwer when test_full and both reset and change_back cases of test_pending compared available transcripts. Ubuntu had 3 failures, 165 passes, 41 skips and 8 deselections. Windows was cancelled. The tests live in tests/integration but are offline tests without the integration marker. Existing fixtures inject analyzers and exercise real scoring.

Commit 15b82c7 adds the content pins jiwer 4.0.0 and RapidFuzz 4.0.1 to requirements-dev.txt. No changes to workflow, markers, optional ML dependencies or coverage. In a new lightweight venv, python -m pip install -r requirements-dev.txt followed by preflight, Ruff check, format check and python -m pytest -q passed after the fix (204 passed, 22 skipped, 8 deselected). [Both remote jobs passed](https://github.com/anadhikag/PRISM/actions/runs/52123888608).

## Behavior and recovery

* The old mixer retroactively changed the last 50 ms of a cut when a longer output required another loop. A short replacement now has one period of track length less 800 samples, with the physical end and start joined by complementary squared-sine weights before selecting the seeded phase. Tracks longer than the 20 s output ceiling retain the previous seeded cuts. The existing minimum of four fades for looping remains. Exact prefixes, a ramp seam, multiple boundaries, repeat and distinct seeds, immutable input and a legacy long cut extend existing silence and calibrated SNR checks. No training seed changes.
* SNR is disabled and labelled inactive without noise. Traffic and forest enable it in dB. Analysis and generation keep visible pending messages and disable the relevant submit button during the chain. Replacement and settings changes remain available. The experimental emotion display uses the original output.
* ZIP preparation copies session mappings under the guard, serializes outside it and rechecks source and version before returning the link. This allows replacement to proceed during preparation. Tests cover repeated exports and replacement inside serialization. No new global caches of audio, text or measurements. Source analysis is already separate from generation. Reference changes and exports only rescore existing transcripts.
* Empty temporary caches, disabled bundle seeding and a synthetic pitch fixture exercise missing base.en, ECAPA, style checkpoint, room model and both noise files without touching working caches. Missing fields stay null. A missing track removes that variant while the other keeps playback and pitch. Invalid WAV and 11 s replacement clear the old source. Existing tests cover unvoiced pitch, an unexpected analyzer failure, redacted diagnostics and generation ticket invalidation.


## Warm browser results

Headless Chrome on loopback, real Gradio app with local timing wrappers, offline verified caches and consented sample_01 (86,357 samples). No transcript or vector in timing data. Fresh analysis before the series, then three rounds of room (bedroom / cathedral), noise (bedroom traffic / forest, 15 dB) and pitch (dry zero / +2), seed 42. No playback before analysis. Server ingestion took 128 ms, source WAV serialization 7 ms and browser upload through acceptance 1.630 s. First Analyse took 61.733 s including 60.528 s in the callback.

| Generation only, seconds | Phase 2A.2 | This run | Median now |
|---|---|---|---|
| Room | 8.844 / 6.115 / 9.814 | 13.719 / 12.295 / 13.350 | 13.350 |
| Noise | 38.602 | 17.521 / 16.983 / 11.251 | 16.983 |
| Pitch | 6.515 | 16.071 / 24.368 / 12.875 | 16.071 |

The prior 12.453 / 10.660 / 13.453 s room numbers also include a fresh Analyse. The current series isolates Generate. This is a comparison across sessions under different host load, not evidence of a speedup.

### Timing detail

Rows follow execution order. Milliseconds rounded. Browser spans click to visible ready feedback. Pre is click to begin, gap includes Gradio dispatch and queue between begin and finish, post includes response and browser observation after finish. CPU is mean host utilization and process utilization (100% per logical processor for process). Peak serving RSS and minimum available system RAM are MiB, sampled around every 200 ms. Browser RAM is outside server RSS.

| Pair | Browser | Pre | Begin | Gap | Finish | Post | RSS | Available | CPU host/process % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R1 | 13719 | 177 | 5 | 265 | 12996 | 276 | 838 | 566 | 87/174 |
| N1 | 17521 | 182 | 2231 | 155 | 14351 | 602 | 794 | 696 | 70/143 |
| P1 | 16071 | 227 | 11 | 270 | 15193 | 371 | 779 | 555 | 94/152 |
| R2 | 12295 | 138 | 6 | 313 | 11578 | 259 | 732 | 615 | 96/179 |
| N2 | 16983 | 136 | 8 | 331 | 16182 | 326 | 669 | 595 | 79/128 |
| P2 | 24368 | 203 | 11 | 2932 | 20761 | 461 | 667 | 522 | 58/108 |
| R3 | 13350 | 2148 | 17 | 330 | 10463 | 393 | 633 | 883 | 77/201 |
| N3 | 11251 | 185 | 5 | 331 | 10364 | 365 | 620 | 751 | 74/212 |
| P3 | 12875 | 205 | 17 | 345 | 11953 | 354 | 604 | 734 | 67/198 |

Total per pair in ms. Settings includes validation. Modify includes WORLD resynthesis when requested. Zero denotes bypass or no calls.

| Pair | Settings | Modify | RIR | Convolve | Load noise | Segment | Mix | WAV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R1 | .09 | 1.87 | 7.20 | 60 | 0 | 0 | 0 | 7.23 |
| N1 | .16 | .72 | 4.05 | 22 | 3050 | 45 | 5.78 | 7.10 |
| P1 | .17 | 1041 | 0 | 0 | 0 | 0 | 0 | 6.29 |
| R2 | .05 | 1.01 | 6.31 | 49 | 0 | 0 | 0 | 6.84 |
| N2 | .06 | 1.10 | 11.41 | 40 | .18 | 35 | 13.69 | 6.40 |
| P2 | .06 | 1374 | 0 | 0 | 0 | 0 | 0 | 7.15 |
| R3 | .12 | .73 | 5.91 | 33 | 0 | 0 | 0 | 7.35 |
| N3 | .05 | 1.84 | 4.67 | 42 | .25 | 23 | 3.72 | 5.28 |
| P3 | .05 | 1151 | 0 | 0 | 0 | 0 | 0 | 2.79 |

Analysis ms. Room total includes feature extraction and prediction. Compare includes metrics and HTML. Nested timings, logging, scheduling and uninstrumented work prevent exact addition.

| Pair | Whisper A/B | ECAPA | WORLD pitch | Emotion | Features | Room total | Compare |
|---|---:|---:|---:|---:|---:|---:|---:|
| R1 | 4469/4142 | 2759 | 403 | 46 | 132 | 253 | 779 |
| N1 | 3727/3992 | 2701 | 349 | 48 | 156 | 324 | 2 |
| P1 | 5570/4275 | 3418 | 586 | 56 | 160 | 339 | 3 |
| R2 | 4257/3869 | 2486 | 359 | 107 | 166 | 348 | 3 |
| N2 | 3881/4900 | 3049 | 408 | 127 | 264 | 506 | 3 |
| P2 | 3686/4081 | 2864 | 655 | 87 | 306 | 2487 | 3 |
| R3 | 3597/3602 | 2517 | 323 | 45 | 137 | 283 | 2 |
| N3 | 3493/3575 | 2571 | 298 | 48 | 103 | 235 | 2 |
| P3 | 3895/3668 | 2641 | 496 | 45 | 103 | 207 | 5 |

Whisper dominated each pair. Each variant decoded once to seven whitespace-delimited words, with base.en INT8, two CPU threads, one worker, beam one, zero temperature and no VAD. No evidence of extra retries at the application boundary. Both variants received full independent analysis, with equal source-length crops and full playback tails. One Whisper load, one ECAPA construction, one style instance and one room model cache miss in the process. Two noise misses total across six lookups. The first load of traffic and forest cost 2718 and 332 ms respectively. Subsequent paired lookups took under 1 ms. Mixing alone was 4–14 ms per pair, consistent in scale with the earlier isolated 10.72 ms.

The 38.602 s delay did not recur. The largest stalls varied across browser dispatch, queue and backend work. In N1 over two seconds elapsed between settings calls outside validation, including timing-log I/O. Instrumentation and shared-host pressure can distort totals. There is no trace for the historical outlier. No evidence warrants changing decoding, skipping independent analysis, caching private results or adding parallel inference. The timed process peaked at 838 MiB sampled RSS with 470 MiB minimum available. These samples cannot establish paging or thermal throttling.


### Final UI repeat

After correcting pending-event handling and explicit WAV replacement, the same nine trials gave room 12.629 / 11.815 / 11.837 s, noise 11.872 / 11.109 / 12.386 s and pitch 13.843 / 12.927 / 14.186 s. Medians were 11.837, 11.872 and 13.843 s respectively. Source ingestion took 50 ms and browser acceptance 1.259 s. No repeat of the 38.602 s outlier in six noisy generations across both series. This process had one Whisper load, ECAPA build, style instance and room model miss, plus one miss per noise asset. The same timing definitions apply below. Queue denotes the dispatch gap. Decode combines A and B. CPU and app are percentages.

Pair|browser|pre|begin|Gap|finish|post|RSS|avail|cpu|app
---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:
R1|12629.04|160.22|11.18|525.41|11649.39|282.84|868|612|77|190
N1|11872.34|148.65|8.57|372.71|10679.73|662.69|883|628|75|194
P1|13843.13|252.15|7.69|280.22|13000.34|302.73|889|631|77|176
R2|11815.03|164.0|8.97|363.67|10806.65|471.73|888|667|77|198
N2|11109.35|190.09|9.31|215.75|10121.21|573.0|874|668|71|214
P2|12927.26|173.68|8.22|399.21|11795.61|550.54|814|697|65|201
R3|11836.82|152.71|5.35|363.05|10699.07|616.64|814|782|60|216
N3|12386.31|365.95|9.26|426.26|11186.43|398.41|814|793|62|213
P3|14186.47|191.66|7.97|346.29|13298.6|341.95|812|667|83|177

Pair|Settings|modify|RIR|convolve|Load noise|segment|Mix|WAV
---|---:|---:|---:|---:|---:|---:|---:|---:
R1|0.17|0.83|7.53|62.29|0|0|0|8.11
N1|0.11|0.92|3.55|34.41|114.23|28.22|6.16|9.83
P1|0.09|1252.93|0|0|0|0|0|2.68
R2|0.06|4.01|16.72|57.12|0|0|0|5.04
N2|0.05|0.38|1.86|24.31|0.13|30.75|3.35|6.93
P2|0.07|1173.93|0|0|0|0|0|6.26
R3|0.05|0.81|6.48|40.61|0|0|0|8.17
N3|0.09|1.32|2.67|36.53|0.19|21.39|5.61|9.49
P3|0.08|818.45|0|0|0|0|0|3.47

Pair|decode|speaker|pitch|Emotion|extract|Room total|comparison
---|---:|---:|---:|---:|---:|---:|---:
R1|7940.96|2572.05|279.78|43.28|122.73|231.01|435.24
N1|6684.92|2930.69|428.01|33.0|97.37|213.19|3.64
P1|8323.94|2778.44|801.93|38.17|135.51|250.46|1.59
R2|7352.41|2660.02|336.43|42.97|113.26|242.11|2.8
N2|6668.58|2747.53|307.95|38.43|94.85|225.15|1.74
P2|7321.9|2688.02|467.93|45.22|106.1|219.29|2.51
R3|7362.1|2689.74|264.98|45.88|97.94|206.5|3.45
N3|7759.5|2685.16|327.98|58.6|106.55|209.66|2.49
P3|9022.75|2825.19|442.35|32.58|115.82|254.88|2.0

## Cold interaction and recovery

An initial instrumented launch took 48.515 s to listen and hit the browser's 65 s analysis timeout while still processing (43.304 s Whisper initialization alone). The first complete warm series above used a fresh process with a 26.539 s launch. A separate process reproduced a missed click after replacing a source while the first analysis was running. Two ingestions but only one analysis reached the server, leaving the replacement pending through a 240 s timeout. Gradio's default once mode on chained heavy events blocked a new submission. With multiple submissions allowed and CPU concurrency still one, the replacement completed in 35.443 s including queueing. Repeating that identical WAV then timed out with the previous completed status and no new ingestion. Replace WAV now accepts uploads directly instead of depending on a change to the cached media URL. User input and explicit clearing have separate handlers. Direct handling alone still failed a repeated selection. An initial quick test raced the first replacement. The corrected test checked actual ingestion counts. Resetting the native picker after upload restored same-file selection. The corrected test verified three distinct ingestions, draft clearing, explicit clear and re-upload.

Fresh servers during final verification, launch to socket measured separately from page load. Uploaded as soon as the page controls were ready, without playing audio first.

* Clear during initial analysis and two overlapping sessions. Launch 26.836 s. Server analysis durations 29.638, 5.176 and 9.028 s including the discarded job. The new sessions completed with distinct transcripts and independent confirmation. Peak RSS 847 MiB, minimum available 502 MiB.
* Immediate Analyse and final warm series. Launch 30.310 s, first Analyse 31.733 s (31.060 s callback). Peak RSS 889 MiB, minimum available 612 MiB. Both SNR sliders enabled only with noise, retaining 15 dB. Source and both variant players advanced after nine generations. Reset A during generation rejected A and retained B, with source playback still usable.
* Replacement during initial analysis followed by the identical WAV. With picker reset, one trial completed both analyses but the repeated transcript equality assertion failed (10 vs 9 words). A fresh instrumented retry verified exact array equality against the expected consented inputs at both ingestion and decoder entry, in the order sample_01, sample_02, sample_02. Only match flags were logged for identity checks. Both replacement transcripts matched on retry and playback advanced. Launch 24.707 s, discarded analysis 27.918 s, replacement click through result 33.033 s including queue, repeat 5.212 s. Peak RSS 852 MiB, minimum available 637 MiB. The earlier mismatch was not instrumented for input equality and remains unresolved. Do not assume bitwise ASR repeatability.

All three scenarios observed one initialization per model per process. The picker-only adjustment followed the warm and two-session series. The actual browser checks used local untracked timing wrappers around production operations. The committed tests use synthetic fixtures.

## Installation and platform limits

Windows 11 x64, CPython 3.11.18, i5-10210U, 8 GB. The existing CPU environment was retained. The [Windows inventory](../../requirements-cpu-win311.txt) resolved all 92 pins independently with uv pip compile targeting Windows Python 3.11, wheels only, both declared indexes. This was a dependency check, not a second full installation. Allow several GiB for the environment, caches and temporary wheel files. From a fresh checkout in PowerShell with 64-bit Python 3.11 installed, use the following commands.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu-win311.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m prism.content.fetch --model base.en
.\.venv\Scripts\python.exe -m prism.voice.fetch
```

The explicit fetch steps need network access or equivalent previously verified local copies. Obtain the original trusted voice/style and acoustics directories from the team, preserving the relative paths under .cache in the [asset manifest](../../scripts/release/assets.sha256). Check SHA-256 before loading, particularly for executable joblib data. These include preprocessing and labels, original style checkpoints, the forest and card, noise manifest and both render WAVs. See [cache details](phase2a1_integration.md). Only the older verification harness additionally requires tiny.en. For local operation set `$env:HF_HUB_OFFLINE="1"` and run `.\.venv\Scripts\python.exe app.py` on loopback. Keep recordings and ZIPs private.

Linux x86-64 Python 3.11 binary-only dry resolution with uv failed on pyworld 0.3.5. A Linux-specific build or trusted wheel and subsequent full resolution, model and browser tests are outstanding. Foundation CI makes no Linux ML claim.

## Verification and release boundary

| Local command in the Windows CPU environment | Outcome |
|---|---|
| python -m pip check | No broken requirements |
| python scripts/preflight.py | Ready |
| python -m pytest -q -rs tests/integration | 21 passed |
| python -m pytest -q tests/acoustics tests/content | 124 passed, 1 skipped |
| python -m pytest -q -rs | 234 passed, 1 skipped, 8 deselected |
| python -m pytest -q tests/voice -m model | 5 passed, 52 deselected, 3 warnings |
| python -m ruff check . and python -m ruff format --check . | Passed |
| git diff --check and git status --short | Reviewed intended files only |

Nine additional cases over 225. Optional source-tree acoustic artifact seeding skipped because the bundle is absent. Default exclusions are five model and three slow tests. SpeechBrain reported torchaudio backend and AMP deprecations. No retraining, held-out evaluation, public deployment or integration into main.

**Local application.** Allow time for first-use initialization before a demonstration. A consented smoke run checks the actual path. No automatic prewarming was added. Loading all models earlier would reserve scarce memory without demonstrating a reduction in total cost. Keep CPU execution serialized. Physical microphone capture and additional devices remain unverified.

**Research.** Proceed to methodology correction before final experiments. Preserve the original experimental emotion model. Generalization, actor exposure, augmentation, acoustic seed policy and repeatability require separate evaluation. Timing on one consented take is not an accuracy or generalization result.

**Deployment.** Gradio requests cleanup checks every 600 s for cached media older than 3600 s. Clearing UI state does not guarantee immediate disk erasure. In-memory ZIP links contain audio and text and downloaded copies persist. Review temporary directory access, retention, browser storage, consent, artifact trust and redistribution before hosting. No speaker vectors in exports. Keep local-only until deployment review, platform verification and research gates are complete.
