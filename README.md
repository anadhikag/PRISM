# PRISM · Controlled speech editing

PRISM is a local Gradio workstation for comparing two edits of the same English speech recording. **When we change pitch, room acoustics or background noise, what happens to the words, speaker identity and vocal expression?** The application lets you listen to the edits and compare measurements with the source. The research also asks whether paired training can make an emotion representation less sensitive to reverberation.

## What you can do

- Record or upload a consented 1–10 second WAV. PRISM converts it to mono 16 kHz float32 and validates duration, levels and sample values.
- Transcribe speech with Faster-Whisper base.en. Check words against a confirmed reference or compare ASR outputs without a reference.
- Measure speaker similarity with ECAPA, inspect WORLD pitch tracks, RMS energy and duration, and optionally see an **experimental** neutral, happy, sad or angry prediction.
- Shift voiced pitch by up to three semitones in either direction. Simulate bedroom, hall or cathedral acoustics, or keep the dry input. Add traffic or forest noise at 5–30 dB requested SNR. The room classifier estimates dry, short, medium or long decay. Scene, SNR and RT60 estimates are unavailable.
- Export the source, A and B audio and a JSON evidence report with settings, measurements, provenance and warnings. Speaker vectors stay in memory. Exports can contain speech and transcripts and should remain private.

Dry means no added reverberation. Existing room sound is still present. This is a speech editing and measurement tool, with no voice cloning or text generation.

## How it works

```mermaid
flowchart TD
    UI[Gradio workstation] --> S[Validated source and session]
    S --> A[Variant A]
    S --> B[Variant B]
    A --> E[Pitch then room then noise]
    B --> E
    S --> M[Independent waveform analysis]
    E --> M
    E --> P[Playback with full tails]
    M --> R[Word scores, speaker cosine, pitch and room]
    R --> Z[Comparison and evidence ZIP]
    P --> Z
```

Each variant starts from the same protected samples. Analysis uses the first N samples, where N is the source length. The audio player keeps the full room tail. Analyzers receive waveform samples alone. Session identifiers prevent stale results from replacing a newer take.

| Area | Responsibility |
|---|---|
| [app.py](app.py), [prism/ui](prism/ui) | Workstation, controls, playback and evidence preparation |
| [pipeline.py](pipeline.py), [contracts.py](contracts.py), [config.py](config.py) | Session lifecycle, processing order, validation and limits |
| [Content](prism/content) | WAV ingestion, ASR, word alignment, reference handling and exports |
| [Voice](prism/voice) | ECAPA, WORLD analysis and pitch edits, experimental emotion and paired learning |
| [Acoustics](prism/acoustics) | Simulated impulse responses, calibrated noise, waveform features and room classification |

## Windows CPU setup

Use 64-bit Python 3.11 and PowerShell from the repository root. The integrated environment was verified on Windows with Python 3.11.18 and CPU Torch 2.8.0. Allow several GB of free space for packages, downloads and caches. On an 8 GB machine, run one ML process at a time. No GPU or hosted inference key is required.

```powershell
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-cpu-win311.txt
& $py -m pip check
& $py scripts/preflight.py
```

Use an existing compatible environment by skipping the creation and installation steps. The Windows lock includes the CPU wheel index and verification tools. The lighter `requirements-dev.txt` supports foundation CI. It omits ML packages needed for real inference. Linux foundation tests pass, but the complete Linux ML stack is unverified. In particular, the Windows binary-only installation procedure has no verified Linux pyworld 0.3.5 wheel path.

### 1. Fetch the public models

The following explicit downloads require network access. They verify pinned hashes and keep files in the ignored repository-local `.cache`. Run these commands in the same PowerShell session.

```powershell
$env:PRISM_ASR_MODEL = "base.en"
$env:PRISM_STYLE = "recovery-v2"
& $py -m prism.content.fetch --model base.en
& $py -m prism.voice.fetch
```

The first command-line fetch installs the [Systran Faster-Whisper base.en conversion](https://huggingface.co/Systran/faster-whisper-base.en) of OpenAI Whisper. The second installs the verified embedding checkpoint from [SpeechBrain ECAPA VoxCeleb](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb). The default local configuration uses English, CPU INT8, beam size 1 and two ASR threads.

### 2. Install the private application handovers

**A clone alone does not contain the trained room forest, noise WAVs or emotion weights.** Obtain the two approved ZIPs privately from the team. In the examples the folder `prism-artifacts` sits next to the repository. Keep downloads and caches out of Git.

For emotion, place `PRISM_voice_recovery_v2.zip` in `../prism-artifacts/voice-recovery-v2/`. Install once into a fresh versioned directory.

```powershell
& $py -m prism.voice.emotion_bundle ../prism-artifacts/voice-recovery-v2/PRISM_voice_recovery_v2.zip
```

The installer verifies the whole ZIP and the four selected files, then installs both seed-42 checkpoints, preprocessing and labels under `.cache/voice/style-recovery-v2-seed42/`. The application uses λ 0, epoch 26. Missing optional emotion assets leave measured prosody available. A failed integrity check requires the correct artifact. The application never chooses another model automatically. For historical replication only, the separately supplied original four-file directory can be installed with `& $py -m prism.voice.fetch --style-dir PATH_TO_ORIGINAL_STYLE` and selected with `PRISM_STYLE=historical`. The research-only paired setting is `recovery-v2-paired`.

For acoustics, obtain Joel's `../prism-artifacts/joel-room-model-current.zip`. The following PowerShell block installs only the five application files into a **fresh** acoustic cache. It checks the archive and each member against the release pins before writing. Run it once. If an installation already exists, skip this block and run the status check below. Never load untrusted joblib files.

```powershell
@'
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile
import io

raw = Path("../prism-artifacts/joel-room-model-current.zip").read_bytes()
if sha256(raw).hexdigest() != "c507ec25aafce6b2a280928250a70fc1c0202492f0a13396e84a2d8a9268797e":
    raise ValueError("Unexpected room archive")
files = {}
with ZipFile(io.BytesIO(raw)) as bundle:
    for line in Path("scripts/release/assets.sha256").read_text().splitlines():
        digest, name = line.split()
        if name.startswith("acoustics/"):
            data = bundle.read(".cache/" + name)
            if sha256(data).hexdigest() != digest:
                raise ValueError(name)
            files[Path(".cache") / name] = data
if len(files) != 5 or Path(".cache/acoustics").exists():
    raise ValueError("Check the release pins and use a fresh acoustic cache")
for path, data in files.items():
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as out:
        out.write(data)
'@ | & $py -
```

### 3. Check and launch

```powershell
& $py -m prism.acoustics.fetch
& $py app.py
```

The acoustic command checks the installed classifier and render tracks. It does not download Joel's handover. Without these assets, room estimates or noise edits may be unavailable. Open the local URL printed by Gradio and grant microphone access only if recording. Sharing is disabled. Temporary files may remain after clearing the screen.

## Try a controlled comparison

1. Upload a relatively dry WAV or record one speaker. Select **Analyse**.
2. Inspect the transcript. Enter or correct a human reference and select **Confirm reference** to measure WER. Without one, the comparison reports ASR disagreement.
3. Set A to bedroom and B to cathedral with no background noise and zero pitch shift. Select **Generate variants**. Listen to both and inspect the transcript changes, speaker similarity and pitch differences.
4. For another comparison, keep the room fixed and vary only pitch or noise. Requested settings and blind measurements are shown separately.
5. Select **Prepare evidence ZIP** to export the current comparison. Use **Replace WAV** or **Clear source** before the next take.

## Final research findings

On eight reserved LibriSpeech speakers, 40 readings produced 160 full playback waveforms. Every primary measurement was available.

| Production room | Corpus word error rate | Median speaker cosine to dry | Median absolute pitch drift (semitones) |
|---|---:|---:|---:|
| Dry | 5.62% | 1.000 | 0.000 |
| Bedroom | 6.98% | .933 | .201 |
| Hall | 7.67% | .899 | .299 |
| Cathedral | 9.37% | .865 | .287 |

Both room forests classified 156/160 production examples correctly. Across the separate 11-condition grid, mean macro-F1 was .82365 for the original application forest and .82479 for the controlled research candidate. Performance varied by noise condition. The candidate showed no consistent advantage. All rooms were simulated. No measured real-room validation was performed.

On 112 RAVDESS takes from actors 21–24, paired learning reduced latent distance. The logistic probe improved while the forest probe worsened on average. **The evidence does not establish disentanglement.** Wet emotion macro-F1 rose from .5088 to .5206 with native augmentation but fell from .4999 to .4779 with the production renderer, exceeding the .02 degradation threshold. Three initializations share one actor split. These actors had historical exposure in the original experiment and were reserved only from corrected development. Both corrected seed-42 models predicted angry for all five unlabeled natural-speech checks. Do not rely on these labels to infer a person's emotional state.

- [Final speech and acoustic evidence](reports/release/phase2c/README.md) and [final voice evidence](reports/release/phase2c/voice.md)
- [Frozen model hashes and settings](reports/release/phase2c/freeze.json), [protocol and interruption record](reports/release/phase2c/protocol.md)
- [Voice development study](reports/voice/recovery_c_results.md) and [controlled acoustic validation](reports/acoustics/corrected_validation.md)

The repository contains the evaluation code, split identifiers, numerical evidence and figures. You can inspect results and run synthetic tests without private assets. The research is closed. The application does not require the training datasets, research probe environment or candidate forest. Exact research replay additionally needs the frozen environment, original datasets, complete private bundles, original style installation, isolated candidate cache and the development gates described in the protocol. The approved candidate cache is a separate team handover under `.cache/room-controlled-v2/`. The application continues to use the original five-clip forest.

## Contributors and attribution

- **anadhikag** — content, ASR and scoring, UI, integration, verification and release.
- **S Sandhya** — voice and style representation, speaker and pitch work, original emotion study.
- **Joel** — room synthesis, noise mixing, feature extraction and room classification.

[LibriSpeech dev-clean](https://www.openslr.org/12/) by Panayotov, Chen, Povey and Khudanpur supplied speech and references. [RAVDESS](https://zenodo.org/records/1188976) by Livingstone and Russo supplied acted speech. [ESC-50](https://github.com/karolpiczak/ESC-50) by Piczak supplied noncommercial engine, horn, bird and cricket clips for the traffic and forest stand-ins. WORLD via pyworld supplies pitch analysis and synthesis.

See the [third-party inventory](THIRD_PARTY.md) and upstream model cards. Preserve applicable notices and attribution. ESC-50 stand-ins are for noncommercial research. Review individual source credits, RAVDESS derivative permissions, model terms and redistribution rights before sharing any bundle or trained derivative. Private handover does not grant public redistribution rights. Keep audio, weights, feature caches and exports outside Git.

## Repository checks

```powershell
& $py -m pytest -q -rs
& $py -m ruff check .
& $py -m ruff format --check .
```

Default tests exclude model, slow and integration markers. CI verifies the lightweight suite on Windows and Ubuntu. For implementation details see [API contracts](docs/API_CONTRACTS.md) and [ownership](docs/OWNERSHIP.md).
