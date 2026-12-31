# Phase 4A.1 · Linux CPU preparation

Scope is the existing workstation at main 692481e. No production image or deployment. Keep the approved frontend separate.

## Runtime target

Use linux/amd64 and the same official CPython 3.11.18 Debian bookworm slim image in both stages. Pin the tested digest below, then review security updates and revalidate before release.

```sh
IMAGE=python:3.11-slim-bookworm@sha256:239247b4474bd06f64928957080b8b3f0e6b889288c1d1c9cbe77ad489628254
docker pull --platform linux/amd64 "$IMAGE"
```

The [disposable check](../.github/workflows/linux-cpu.yml) shows the exact mounts and commands. In a clean builder with the repository at the working directory run

```sh
apt-get update -qq
apt-get install -y --no-install-recommends g++
sh scripts/release/build_linux_world.sh /check/wheels
```

[pyworld 0.3.5](https://pypi.org/pypi/pyworld/0.3.5/json) publishes a Windows wheel and source. The script checks the archive hash and builds against NumPy 2.4.6 with Cython 3.1.2, wheel 0.45.1 and setuptools 80.9.0. g++ pulls the C toolchain and development libraries. The official image supplies matching Python headers. Transfer only the wheel directory into a fresh runtime.

```sh
python -m venv /check/env
. /check/env/bin/activate
python -m pip install --no-cache-dir --find-links /check/wheels -r requirements-linux-cpu.txt
python -m pip check
```

No extra runtime apt packages were needed for the tested WAV path. Keep the base C/C++ libraries. Wheels supply usable OpenMP and libsndfile 1.2.2 without a separate libgomp1 or libsndfile1 install. PyAV 18.1.1 supplies codecs. Test browser microphone conversion and compressed inputs separately before deciding on system ffmpeg/ffprobe for pydub. Do not copy compiler tools into runtime.

| Scope | Selection |
|---|---|
| UI and signal processing | Reuse requirements.txt once for Gradio 6.34.0, NumPy 2.4.6, SciPy 1.17.1 and SoundFile 0.14.0. |
| Content | faster-whisper 1.2.1, CTranslate2 4.6.3 CPU int8, jiwer 4.0.0 and RapidFuzz 4.0.1 for scoring. Constraints pin transitive Hub 2.8.0, tokenizers, ONNX Runtime and PyAV. |
| Voice | Linux cp311 manylinux_2_28 x86_64 Torch and torchaudio 2.8.0+cpu from hash-pinned official CPU URLs. No CUDA, NVIDIA or Triton packages. SpeechBrain 1.0.3 imports requests 2.32.5 during ECAPA initialization even though pip check passed without it. SpeechBrain and WORLD need the existing APIs. Keep setuptools below 81 for pkg_resources. Review torchaudio deprecations before upgrades. Keep voice/train.py for feature preprocessing and network construction. |
| Acoustics | scikit-learn 1.9.1 exactly matches the model card. Keep joblib 1.6.0. Only load trusted verified pickles. |
| Excluded | Windows wheel tags, Windows lock and platform helpers, pytest and Ruff (development only), psutil (profiling), training datasets, recovery plots and matplotlib. No librosa dependency. |

[Linux requirements](../requirements-linux-cpu.txt) and [constraints](../constraints-linux-cpu.txt) pin the observed resolution. This is version reproducibility. For release retain a reviewed wheelhouse with hashes and build provenance.

## Prepare privately before building

Follow the [13-file register](runtime-assets.md) and [rights review](../THIRD_PARTY.md#frozen-workstation-assets). Start in a fresh checkout with no .cache. Use the approved workstation cache as the source. Alternatively, in a separate clean preparation checkout with dependencies run `python -m prism.content.fetch --model base.en` and `python -m prism.voice.fetch`, then supply the eight private files at their registered paths under .cache. Never use broad home-directory caches.

```sh
python -m scripts.release.stage_runtime --source ../PRISM-workstation/.cache
python -m scripts.release.stage_runtime --verify
```

The standard-library tool checks exact case, tree shape and SHA-256, rejects links and unknown entries, rechecks a temporary copy and refuses an existing target. Only the frozen paired checkpoint and known installer receipt may accompany the source. Neither is copied. Use a quiescent trusted source. Reserve at least 227 MiB extra for staging. Treat the ignored .cache as private. Git ignores do not filter Docker contexts. Use an explicit allowlist and a read-only mount for local private testing.

| Option | Startup and reliability | Cost and reproduction |
|---|---|---|
| A · authorised private layer | Larger cold pull, then offline startup | Adds 226.71 MiB raw. Registry storage and pulls. Fixed digest, simple rollback. |
| B · private Blob | Smaller image, extra transfer and authentication on scale from zero unless cached | Storage, requests and possible bandwidth charges. Version and verify each object, handle outages and retries. |
| C · controlled preparation | Public hosts needed only at preparation time. Private inputs supplied separately. | Repeatable pinned downloads with no runtime request charges. Final size depends on delivery. |

Prefer C for preparation and A for a demo only after clearance. Until then keep assets local. B adds operational complexity for one replica. Private storage alone does not resolve use rights.

## Next private validation

Inside a fresh runtime with verified .cache present, network disabled and a writable temporary directory for the unprivileged user, run

```sh
export PRISM_ASR_MODEL=base.en PRISM_STYLE=recovery-v2 GRADIO_ANALYTICS_ENABLED=False
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export HOME=/tmp GRADIO_TEMP_DIR=/tmp/gradio
/check/env/bin/python -B -m scripts.release.stage_runtime --verify
/check/env/bin/python -B -m scripts.release.linux_smoke --full-assets
```

For an isolated UI test use `GRADIO_SERVER_NAME=0.0.0.0 GRADIO_SERVER_PORT=7883 /check/env/bin/python -B app.py` with host access restricted to loopback. One process, one heavy CPU queue slot, planned 0–1 replicas. Loading is lazy. ASR uses one worker, two threads and beam one. ECAPA and emotion initialize under locks. Room forest and noise are process cached. Gradio state is per session and disappears on restart. Thread variables above are candidates. Measure Torch inter-op separately before changing code.

Allow ephemeral space for 24 MB upload limit, decoded files and outputs. Gradio scans every 600 seconds for cache files older than 3600 seconds. Evidence ZIP and base64 link add memory per session. Test cleanup, abandoned sessions, concurrent uploads, export privacy and restart loss. Measure disk high-water, cold start, RSS, thread count and latency under 2 vCPU / 4 GiB before setting storage and readiness budgets.

## Development evidence

Windows 11 AMD64 i5-10210U, eight logical processors, about 7.83 GiB visible and 0.83 GiB available at inspection, 4.26 GiB free disk. Python 3.13 and 3.14 installed alongside project environments in the original, acoustics, voice and integration worktrees. Integration Python 3.11.18 matched requirements-cpu-win311.txt. No relevant runtime overrides detected. No accessible Docker CLI, Desktop configuration, daemon or Podman. WSL default 2 with no distributions. No host changes.

Windows synthetic 6.403 s speech, sequential calls after Gradio construction, default threads. Measurements include lazy loading on the first call and exclude browser overhead.

| Input | Predicted room | Output seconds | Wall seconds | Cumulative peak working set MiB |
|---|---|---:|---:|---:|
| Dry | dry | 6.403 | 12.64 | 687 |
| Bedroom + traffic | short | 6.753 | 2.97 | 852 |
| Cathedral + forest | long | 8.803 | 3.51 | 873 |

23 process threads observed after each call. All returned ASR, speaker and emotion results. Synthetic labels do not establish accuracy. These measurements cannot predict constrained Linux capacity.

Linux CI used ephemeral containers, a read-only source tree, UID 10001 and offline inference. Torch reported two intra-op and four inter-op threads on the initial runner. Private classifier deserialization, recovery-v2 inference, both real scene renders, live browser and export checks remain for private Linux testing. Keep development preflight separate from runtime installation.

```sh
python -m pip install -r requirements-dev.txt
python scripts/preflight.py
python -m pytest -q tests/integration
python -m pytest -q
python -m pytest -q -m model
python -m ruff check .
python -m ruff format --check .
```

Phase 4A.2 still needs a minimal build context, production multi-stage Dockerfile, non-root write policy, offline private checks, resource limits and benchmark, dependency and notice review, and a health check. No cloud provisioning until rights and operating limits are resolved.
