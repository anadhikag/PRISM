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
| LibriSpeech dev-clean | [OpenSLR 12](https://www.openslr.org/12), CC BY 4.0. Panayotov, Chen, Povey and Khudanpur, "LibriSpeech", ICASSP 2015. Archive SHA-256 is pinned in prism/acoustics/fetch.py | Training and evaluation. Attribute if audio or derivatives are shared. Not yet downloaded or reviewed |
| RIR and noise database | [OpenSLR 28](https://www.openslr.org/28), Apache-2.0 | Optional measured RIR check. Not yet downloaded or reviewed |
| Traffic and forest recordings | To be recorded by the team | Pending. Record author, date, consent location, SHA-256 and redistribution decision before use |
| MS-SNSD speech (Edinburgh 56 speaker set, derived from VCTK) | [microsoft/MS-SNSD](https://github.com/microsoft/MS-SNSD), [Edinburgh DataShare 2791](https://datashare.is.ed.ac.uk/handle/10283/2791), CC BY 4.0 | Trained the current classifier. Attribute on release. Team licence review pending |
| MS-SNSD noise | Same repository. Freesound files under CC0, DEMAND files under CC BY-SA 3.0 | Training and validation augmentation. Team licence review pending |
| ESC-50 engine, car horn, birds, crickets | [ESC-50](https://github.com/karolpiczak/ESC-50), K. J. Piczak, CC BY-NC 3.0 | Stand-in traffic and forest noise. Noncommercial only |
| room_rf.joblib | Trained from MS-SNSD speech and ESC-50 noise | Keep local until licences are reviewed |
