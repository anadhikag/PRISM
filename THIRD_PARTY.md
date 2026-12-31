# Third-party inventory

Direct dependencies are pinned in the root requirements files. Preserve upstream notices and review bundled binaries before redistribution.

| Package | Project licence | Use |
|---|---|---|
| [Gradio](https://github.com/gradio-app/gradio) | Apache-2.0 | UI |
| [NumPy](https://github.com/numpy/numpy) | BSD-3-Clause | Samples and validation |
| [SciPy](https://github.com/scipy/scipy) | BSD-3-Clause | Signal processing dependency |
| [SoundFile](https://github.com/bastibe/python-soundfile) | BSD-3-Clause | WAV I/O dependency |
| [pytest](https://github.com/pytest-dev/pytest) | MIT | Testing |
| [Ruff](https://github.com/astral-sh/ruff) | MIT | Lint and format |
| [scikit-learn](https://github.com/scikit-learn/scikit-learn) | BSD-3-Clause | Room classifier |
| [joblib](https://github.com/joblib/joblib) | BSD-3-Clause | Local model file |

SoundFile wheels may include libsndfile (LGPL-2.1-or-later). Review wheel-specific notices, including numerical libraries, before packaging.

## Asset record template

For each model, dataset, impulse response or recording, supply name, author, source URL, revision, SHA-256, licence URL, attribution text, intended use, consent evidence location, redistribution decision, reviewer and date. Keep uncertain assets local. No external speech assets or model weights are included. Verify RAVDESS terms separately before releasing derivatives.

## Acoustics assets

None of these files are in git.

| Asset | Source and licence | Use and redistribution |
|---|---|---|
| LibriSpeech dev-clean | [OpenSLR 12](https://www.openslr.org/12), CC BY 4.0. Panayotov, Chen, Povey and Khudanpur, "LibriSpeech", ICASSP 2015. Archive SHA-256 is pinned in prism/acoustics/fetch.py | Trained and validated the current classifier. Attribute if audio or derivatives are shared. Team review pending |
| RIR and noise database | [OpenSLR 28](https://www.openslr.org/28), Apache-2.0 | Optional measured RIR check. Not yet downloaded or reviewed |
| MS-SNSD speech (Edinburgh 56 speaker set, derived from VCTK) | [microsoft/MS-SNSD](https://github.com/microsoft/MS-SNSD), [Edinburgh DataShare 2791](https://datashare.is.ed.ac.uk/handle/10283/2791), CC BY 4.0 | Earlier experiments only |
| MS-SNSD noise | Same repository. Freesound files under CC0, DEMAND files under CC BY-SA 3.0 | Earlier experiments only |

## Frozen workstation assets

See [the file register](docs/runtime-assets.md) for exact hashes and paths. No weights, training examples or recordings are distributed with this PR. A hosted demo needs a separate use review even if the container registry is private.

| Component | Source and terms | Release decision |
|---|---|---|
| English transcription | [OpenAI Whisper](https://github.com/openai/whisper#license) code and weights, [SYSTRAN base.en conversion](https://huggingface.co/Systran/faster-whisper-base.en), [faster-whisper](https://github.com/SYSTRAN/faster-whisper) and [CTranslate2](https://github.com/OpenNMT/CTranslate2) list MIT | Controlled fetch. Include copyright and licence texts for copies, including tokenizer materials. |
| Speaker verification | [SpeechBrain ECAPA](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) revision 0f99f2d0ebe89ac095bcc5903c4dd8f72b367286 lists Apache-2.0. [VoxCeleb](https://www.robots.ox.ac.uk/~vgg/data/voxceleb/vox1.html) metadata CC BY-SA 4.0 is separate from underlying video rights. | Controlled checkpoint fetch. Preserve licence, attribution, applicable NOTICE and change records. No source recordings. Review consent for hosted voice processing. |
| Emotion encoder, statistics and labels | PRISM recovery-v2 seed 42, Livingstone & Russo (2018), [RAVDESS speech](https://zenodo.org/records/1188976), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) | Local only pending review of noncommercial purpose, adaptation and share-alike applicability to derived files, and project owner permission. Seek separate permission where needed. |
| Traffic and forest WAVs | Piczak, [ESC-50](https://github.com/karolpiczak/ESC-50), [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/). Freesound contributors retain individual rights. PRISM resampled, levelled, trimmed and concatenated clips. | Hold hosting, downloadable evidence and image distribution until original titles, authors, links, individual terms, modifications and demo purpose are cleared. |
| Room forest and metadata | PRISM feature v2, LibriSpeech dev-clean plus ESC-50 training noise. See dataset entries above. | Keep private pending derived-model and project rights review. No automatic conclusion about licensing of learned parameters. |

The [ESC-50 metadata](https://github.com/karolpiczak/ESC-50/blob/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/meta/esc50.csv) SHA-256 was ca660da60191a97de289983a05821c9382d852a38a2ba8428980816b68cf6246. Replaying the seed 42 render split in prism/acoustics/prepare_noise.py gives these candidate Freesound IDs before silence filtering. Verify each against the original recording and render history before crediting it.

- Traffic (engine, car horn) — 201988, 22882, 191015, 141240, 24074, 145577, 144137, 50661, 179868, 50455, 125520.
- Forest (birds, crickets) — 257839, 243448, 155577, 38560, 242490, 155579, 155578, 215179, 83270, 129338.

Before packaging, collect exact wheel notices including Torch/torchaudio, SpeechBrain, WORLD, PyAV and bundled FFmpeg codecs, libsndfile and OpenMP. Software notices do not establish audio rights.
