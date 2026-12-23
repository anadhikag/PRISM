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

SoundFile wheels may include libsndfile (LGPL-2.1-or-later). Review wheel-specific notices, including numerical libraries, before packaging.

## Asset record template

For each model, dataset, impulse response or recording, supply name, author, source URL, revision, SHA-256, licence URL, attribution text, intended use, consent evidence location, redistribution decision, reviewer and date. Keep uncertain assets local. No external speech assets or model weights are included. Verify RAVDESS terms separately before releasing derivatives.
