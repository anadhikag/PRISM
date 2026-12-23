# Member 1 • Content, comparison UI and exports

Read the root AGENTS.md and docs/OWNERSHIP.md first. The following Round 2 work starts after Phase 0.

Outcome A user can compare the same utterance under two settings, see exactly which words
changed and download evidence tied to the audio being played.
Write access prism/content/**, tests/content/**, reports/content/**. Also app.py and
tests/contract/**. From Day 4 add pipeline.py, config.py, requirements.txt, README.md,
replay.py, scripts/release/**, tests/integration/** and reports/release/**.

## Day 1  /  Establish a reliable reference

In audio.py, decode WAV with soundfile, average channels in float64 and resample with
scipy.signal.resample_poly. Check finiteness and duration, scale only peaks above 1, then validate
RMS. Configure microphone input as WAV. Clear prior outputs before accepting a new source.
In api.py load Systran/faster-whisper-tiny.en on CPU with compute_type="int8", language="en",
beam_size=1. Consume the segments iterator. Join stripped text in order. In tests/contract/doubles.py
provide deterministic stand-ins for page 3. Inject them into the UI handler in tests only.

## Day 2  /  Make the edits auditable

Use difflib for a word-level highlight and jiwer for word error rate (WER). Lowercase, strip
punctuation consistently and collapse spaces. With a human reference, WER = (substitutions +
deletions + insertions) / reference words. Without one, label the comparison “ASR disagreement” and
leave WER null.
In benchmark.py compare tiny.en with base.en on 10 English dev-clean clips of 1–10 s from the
validation speakers on page 6. Use identical settings. Pick the lower corpus WER among models with
median warm decode under 4 s per five-second clip. If neither qualifies, retain tiny.en and log the miss.
In report.py build a ZIP with source.wav, A.wav, B.wav and report.json. Save float WAVs. Include run
ID, sample rate, model revisions, seed, timings and per-clip SHA-256, settings, analysis and warnings.
Keep speaker vectors in session memory only. Export scalar cosine and pitch differences.

## Day 3  /  Tests that must pass

Audio Five seconds of stereo 48 kHz becomes 80,000 samples. Reject corrupt, silent,
nonfinite and 11 s files. Accept a valid 12 s rendered tail for analysis.
Scoring One deletion from four words gives 0.25 WER. Empty reference gives null.
Matching words with different case or terminal punctuation give zero.
UI and export Run the screen with injected doubles. Replace the source during a pending job and
discard the late result. Reopen the ZIP, verify hashes and strict JSON, then
transcribe a real clip without doubles.

Keep views in layout.py and components.py, handling in callbacks.py and styling in theme.py and styles.css. Use pipeline injection in tests.
