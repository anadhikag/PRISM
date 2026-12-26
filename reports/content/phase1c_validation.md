# Phase 1C validation · Member 1

**Keep base.en at two CPU threads and one worker.** No inference or scoring changes. The comparison table previously showed fixed dashes even with measurements in session memory. It now reads the export's scalar fields and sanitized stage warnings. The live app still connects content only. See [handoff](handoff.md) for commands, versions and scope.

## Method

Windows 11, i5-10210U, 4 physical / 8 logical cores, 8,023 MiB physical RAM, CPython 3.11.18. Timings in seconds from `perf_counter`. All model jobs ran sequentially with verified local artifacts and HF Hub offline. The host was shared. A separate pip installation was active during profiling, so file and CPU contention were possible. No cache flush, security changes or controlled idle baseline. The tables describe fresh interpreters with potentially warm filesystem caches.

Run `python -m tests.content.profile_cpu ../prism-data/dev-clean.tar.gz` from the root. It checks the archive digest, exact split and manifest, sends validation samples to isolated workers, and compares text in memory. No benchmark file is written. CPU is psutil system utilization across the worker interval including imports and inference. Free RAM is available memory before configuration. RSS values are point samples in MiB. None measures a true peak.

## Startup

Alternating tiny and base on manifest row 1. Start measures process launch to the child's first clock read. API includes dependencies such as NumPy. Init is the first get_model call, including verified path lookup, file opening, hashing, lazy Faster-Whisper import and construction. CT2 is nested inside the whole WhisperModel constructor (Ctor). First and next are complete public transcribe calls after initialization.

|Trial|Start|Config|API|File checks|SHA-256|Import|CT2|Ctor|Init|First|Next|CPU %|Free MiB|Max sampled RSS|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|tiny 1|0.120|.002|.321|.0027|.340|4.020|.433|.591|4.998|3.102|.763|44.1|1150|123.1|
|base 1|0.296|.002|.270|.2825|3.284|.451|.668|.811|4.907|2.134|1.902|49.1|1094|160.7|
|tiny 2|0.156|.003|.488|.0008|.271|.486|.376|.541|1.301|1.189|.691|72.0|1132|122.0|
|base 2|1.558|.002|.285|.0005|.434|.537|.548|.654|1.626|1.520|1.611|48.3|1082|159.5|
|tiny 3|0.310|.002|.262|.0008|.239|.459|.336|.514|1.214|1.120|1.100|72.0|1059|120.9|
|base 3|0.097|.002|.403|.0006|.452|.487|.590|.735|1.677|1.822|1.358|58.1|1138|159.6|

Cache path discovery took 0.04–0.20 ms. Each successful process made one directory lookup, four existence checks, four digests and one CT2 construction. Repeated calls reused the same object. The first tiny import and first base file reads explain most of those two outliers. SHA timing includes reading bytes. The historical 26.095 s initialization was not reproduced or attributed. Removing integrity checks or prewarming would not address the different observed costs reliably.

## Thread experiment

First three approved validation rows in order, chosen by position before measuring. C1 = 3576-138058-0013 (4.715 s), C2 = 3752-4943-0010 (5.080 s), C3 = 3853-163249-0023 (4.980 s). Each base.en process warmed once on C1, then ran each clip three times with unchanged settings. Times include validation, cache access and segment exhaustion. They exclude loading and preprocessing. Overall median and median latency/audio duration (RTF) pool nine runs.

|Threads|Warm-up|C1 median|C2 median|C3 median|Overall|RTF|Maximum|Max sampled RSS|CPU %|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|1|2.292|2.355|2.092|2.188|2.188|.455|3.055|160.5|41.0|
|2|1.924|1.876|1.630|1.544|1.630|.331|2.007|158.4|59.3|
|4|1.831|1.744|2.036|1.912|1.912|.384|2.161|161.6|89.9|

All repeats and thread configurations agreed verbatim per clip. Two threads won two clips and the pooled median. Four helped C1 only and coincided with the highest system utilization. The fixed order, small sample and varying load limit generalization. No performance patch or before/after speedup claim.

## Application measurements

Instrumented app.main on loopback with real headless Chrome. Build took 1.376 s after imports, RSS 132.5 MiB. No weights or Faster-Whisper import at build. Alternated consented R1 and R2 for ten queued analyses, replacing the take nine times. Timed pipeline analysis inside the callback, excluding upload, queue and browser. First WAV ingestion took 11.906 s, later ones 0.018–0.084 s. Ingestion includes lazy resampling dependencies when needed. No separate causal attribution. RSS was 195.9 before analysis, 196.1 after verification (0.820 s), 299.3 after loading (11.300 s including imports).

|Cycle|1|2|3|4|5|6|7|8|9|10|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Analysis s|16.159|2.837|2.453|1.912|1.682|1.809|2.120|1.815|2.054|2.293|
|RSS after load_wav|195.9|309.0|309.5|309.8|309.7|309.7|309.3|308.1|308.1|308.1|
|RSS after analysis|308.2|308.7|309.8|309.8|309.7|309.7|308.5|308.0|308.1|308.1|
|RSS after ZIP callback|–|–|–|–|–|309.8|308.1|308.1|308.1|308.1|

Median 2.087 s including first use, maximum 16.159 s. Warm median 2.054 s, maximum 2.837 s. Sampled maximum 309.8 MiB. No persistent growth in this short run. One WAV decode per selection, one ASR decode per analysis and no stale or failed cycles. The separate player preview reads original bytes again without resampling. Immutable pipeline copies protect module boundaries.

Two contexts then submitted different recordings back to back, serialized by Gradio. Reconfirmation, repeated downloads with distinct filenames and the same current run, independent unconfirmed download, slider invalidation, reset click and removal during processing passed. Across the instrumented browser test there were 14 analyses, 14 decodes, eight verified downloads and one model verification/load. The last sampled RSS was 271.8 MiB. No extra ASR during confirmation or export. In-memory data links clear on changes. Saving the ZIP creates a client copy. Gradio can retain media in its temporary cache (600 s sweep, 3600 s age). Session isolation alone cannot guarantee URL confidentiality or deletion.

## Evidence audit

[LibriSpeech dev-clean, OpenSLR 12](https://www.openslr.org/12/) by Panayotov, Chen, Povey and Khudanpur, CC BY 4.0. The archive hash and all ten manifest IDs, speaker IDs, durations and FLAC hashes matched. Numeric speaker split 24/8/8, 40 unique. Validation 3576, 3752, 3853, 5338, 5536, 5694, 5895, 6241. Test 6295, 6313, 6319, 6345, 7850, 7976, 8297, 8842. Archive indexing used member names. Only validation members were opened for audio or references. No held-out inference in either benchmark path.

A separate pass with both models reproduced all 20 per-clip primary and secondary counts and rates. Tiny had 8 substitutions and 1 insertion, base 5 substitutions and 2 insertions, both over 146 words. Original [selection evidence](phase1b_benchmark.md) remains authoritative. Historical timings vary. Review of tracked content reports found dataset examples only, no personal speech, credentials or absolute local paths.
