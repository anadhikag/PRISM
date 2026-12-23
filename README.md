# PRISM · Controlled speech editing

PRISM will compare the words, speaker identity, prosody and acoustic background of the same utterance under two edits. Start with a dry take. Adding a room cannot remove existing reverb.

**Phase 0** provides local WAV upload, recording, playback, reference text and two independent control panels. Analysis, generation, scoring, downloads and held-out results are pending. No weights, training, speech conversion or deployment are included. Upload validation and resampling belong to Member 1 in Day 1. Use 1–10 seconds of consented WAV audio for preview.

## Run locally

Use 64-bit Python 3.11 on Windows 11 or Linux, a CPU and a modern browser. An 8 GB laptop is sufficient for the foundation. Run commands from the checkout. No API keys or GPU are needed.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe scripts/preflight.py
.\.venv\Scripts\python.exe app.py
```

### Linux

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-dev.txt
python scripts/preflight.py
python app.py
```

Open the local address printed by Gradio. Allow microphone access only for recording. Clear removes the selection and reference from the screen. Gradio may retain temporary files until cache cleanup. Keep sharing off.

## Architecture and checks

`app.py` launches `prism/ui`. The future ingestion adapter feeds an immutable source to `pipeline.py`. Each variant runs pitch → room → noise → independent analysis. Only waveform samples reach analyzers. `contracts.py` defines types and validation, and `config.py` defines shared limits and paths.

Use the environment's Python below. In PowerShell substitute `.\.venv\Scripts\python.exe` for `python` if the environment is inactive.

```sh
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
python -m pytest tests/content
python -m pytest tests/voice
python -m pytest tests/acoustics
```

Start with [ownership](docs/OWNERSHIP.md), [development](docs/DEVELOPMENT.md) and [API contracts](docs/API_CONTRACTS.md). Each module's AGENTS.md includes its Day 3 checklist.
