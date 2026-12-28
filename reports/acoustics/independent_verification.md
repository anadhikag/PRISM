# Independent acoustics verification

**Ready for controlled local integration.** The supplied classifier and real playback assets work offline, including noise before estimation. Windows test portability, research noise matching and redistribution remain open. No implementation or test edits.

## Revision and acquisition

Fetched origin and created verify/acoustics directly at 11b5d270b0ee33d50b1fa0431eb31cebece9573b in PRISM-acoustics. Used parent d03648811ae08b6bfd4abb9be79008f2d3572ff2 as the prior baseline because its fetch.py is exactly zero bytes and it has both reported defects. The earlier audit ID was not separately available. Diff limited to assets.py, fetch.py, mix.py, handoff.md and test_render.py. No training or classifier change in the patch.

9.69 GiB free initially. Created separate .venv from Python 3.11.18 and used `python -m pip install -r requirements-dev.txt -r prism/acoustics/requirements.txt`. No torch in this environment. The first package metadata query during installation found sklearn absent. Waited for installation and confirmed 1.9.1 before any classifier load.

Use the trusted joel-room-model-current.zip. Inspect names and sizes first. Require a new empty destination, whitelist the 13 file names under .cache/acoustics, read by exact member name and write exclusively to those same paths. Six directory entries need no extraction. Preserve model/{room_rf.joblib,model.json,manifest.csv,evaluation.json}, noise/assets.json and noise/{render,train,val,test}/{traffic,forest}.wav. Checked all installed bytes against ZIP again after inference. No changes to experiment records.

* Model 3,545,161 bytes. SHA-256 `732f32f4aa0e71ca0988f3f0d662658ec7cdafe921cf0e65a721099f1ece2148` matches independent pin, model card, evaluation and room_results.md. Only trusted joblib with matching version loaded.
* Feature v2, dev-clean, five clips per speaker, 2,284 training windows per card, noise enabled, 160 validation rows. Manifest has 480/160/160 train/validation/test rows, 20 per speaker. Disjointness check passed. Test rows are metadata only. No held-out speech decoded. Historical holdout use cannot be proven from a manifest.
* Eight WAV SHA-256 matches against assets.json. Traffic / forest bytes by split are render 1564844 / 1520044, train 5734444 / 6401644, val 2041644 / 2648044 and test 1329644 / 1457644. Test noise checked as bytes only.
* Restored fetch.py supports status, --noise-dir and --librispeech. It has no trusted ZIP or model import option. Manual installation above works. Bare `python -m prism.acoustics.fetch` passed. It checks the classifier and render pair only. Avoid --librispeech here and never run evaluate.main against archived records because it can reuse or write evaluation.json.
* prepare_noise.py describes ESC-50 engine/car horn and bird/cricket mixtures under CC BY-NC 3.0. Local experiment only. Before publication obtain per-source credits and provenance, verify permissions for intended use, document transformations and attribution or replace with cleared team recordings and revalidate. Hashes alone cannot establish rights.

## Playback and isolation

In **two fresh processes** the first operation was render(sample 01, room="bedroom", noise=scene), once per scene. Both returned 91,956 samples and model.load cache hits and misses both stayed zero. assets.load_noise now invokes seed_from_bundle on a missing file. An additional empty temporary cache with BUNDLED redirected in memory to the installed assets also rendered forest first and then estimated short. Missing noise and classifier in an unseeded temp root raised MissingWeights. The previous initialization dependency is resolved. A partial subdirectory still needs explicit repair.

The real API ran with Python DNS and connect attempts rejected. All 60 renders passed contract checks including finite contiguous mono float32 within bounds. No source mutation. Dry/none byte-identical. Added samples 0 / 5599 / 14399 / 38399. Fixed seed 42 repeated exactly. Seed 43 changed every nonidentity output. Retained full arrays for playback and passed only the first N original samples of each variant to estimate. Scene, SNR and RT60 always None.

For five sources × four rooms × both tracks × requested 5/10/15/20/30 dB, used production output, reversed the common peak gain, subtracted float64 wet signal and compared signal and residual RMS on N samples. Maximum absolute error 8.52e-8 dB or less across 200 checks (limit 0.25). This measures a known mix, separate from blind estimation. Unit-RMS residuals across rooms and levels differed by at most 8.22e-7 RMS. Seed 42 starts at sample 69829 of 782400 traffic and 67830 of 760000 forest. **Room length coupling resolved for supplied playback tracks.**

Two limits remain.

1. train.py lines 85–97 assign room-specific rir_seed and line 133 also uses it for noise. evaluate.py calls render_row. Each take shares scene and SNR but uses four different seeds (160 distinct for 40 validation takes). Add a separate per-take noise seed to plan and manifest and use it in render_row, keeping RIR seeds distinct. Version this change and repeat noisy validation before citing controlled comparisons. Do not silently change historical experiments.
2. mix.segment rolls the full track. For short replacements the crossfade rewrites previous samples when one length crosses the loop boundary. A synthetic ramp of 16,000 samples produced unequal common prefixes at lengths 15,999 and 17,000. Use a fixed crossfaded stream before slicing and test both sides of the boundary. No such length issue with this bundle.

## Consented recordings

Cells show predicted class / render ms / estimate ms. Seconds include the complete tail. Expected is the simulation class only. Matches were 20/20 quiet, 13/20 traffic and 15/20 forest. No runtime failures. Noise often pushed hall to long. No claim about actual recording rooms.

| Clip | Room | Expected | s | Quiet | Traffic 15 dB | Forest 15 dB |
|---|---|---|---:|---|---|---|
|01|dry|dry|5.3973|dry / 0.63 / 364.97|dry / 12.54 / 49.61|dry / 9.67 / 57.17|
|01|bedroom|short|5.7473|short / 12.98 / 53.73|short / 26.07 / 71.47|short / 23.12 / 87.8|
|01|hall|medium|6.2973|medium / 13.69 / 54.36|medium / 26.58 / 55.77|long / 25.82 / 53.11|
|01|cathedral|long|7.7973|long / 18.44 / 46.83|long / 31.92 / 44.36|long / 23.74 / 45.01|
|02|dry|dry|4.8213|dry / 0.38 / 41.92|dry / 9.15 / 45.63|dry / 10.81 / 66.8|
|02|bedroom|short|5.1712|short / 10.07 / 50.82|long / 21.44 / 46.48|short / 22.71 / 46.2|
|02|hall|medium|5.7213|medium / 9.13 / 36.17|long / 16.8 / 37.82|long / 23.49 / 35.64|
|02|cathedral|long|7.2213|long / 12.48 / 46.62|long / 32.42 / 58.41|long / 32.54 / 59.94|
|03|dry|dry|6.1867|dry / 0.24 / 51.78|dry / 13.04 / 61.97|dry / 7.95 / 56.35|
|03|bedroom|short|6.5366|short / 12.31 / 61.73|long / 29.24 / 72.11|short / 21.04 / 58.97|
|03|hall|medium|7.0866|medium / 19.29 / 50.14|long / 25.58 / 66.52|long / 25.58 / 44.81|
|03|cathedral|long|8.5866|long / 29.35 / 78.16|long / 51.1 / 53.67|long / 34.25 / 56.53|
|04|dry|dry|6.144|dry / 0.19 / 46.59|short / 9.29 / 43.72|short / 13.05 / 61.29|
|04|bedroom|short|6.4939|short / 17.62 / 77.26|medium / 30.69 / 46.5|short / 22.89 / 74.62|
|04|hall|medium|7.0439|medium / 15.92 / 55.24|medium / 32.78 / 49.11|medium / 24.72 / 78.12|
|04|cathedral|long|8.5439|long / 24.97 / 46.86|long / 30.53 / 47.87|long / 35.61 / 89.93|
|05|dry|dry|6.5707|dry / 0.57 / 94.0|dry / 14.99 / 78.39|dry / 14.24 / 70.25|
|05|bedroom|short|6.9206|short / 15.22 / 74.95|short / 33.68 / 79.83|short / 28.38 / 56.91|
|05|hall|medium|7.4706|medium / 15.69 / 58.35|long / 24.6 / 63.4|long / 29.57 / 72.65|
|05|cathedral|long|8.9706|long / 28.03 / 62.09|long / 38.1 / 75.61|long / 46.03 / 74.05|

Cold model.load 8.354 s including lazy imports. Process working set 157.5 MiB after load, 191.9 MiB after checks. Median segment plus scaling time 10.72 ms excluding convolution and limiter. Times are single-machine observations. Separate `python -m prism.acoustics.smoke CONSENTED_CLIP.wav` passed all six settings using its full-waveform estimator.

## Validation replay

Verified local dev-clean.tar.gz against fetch.LIBRISPEECH_SHA256. Streamed only 40 exact regular FLAC members selected by the original val manifest into temporary storage. Speakers 3576, 3752, 3853, 5338, 5536, 5694, 5895, 6241 only. Followed evaluate.evaluate with original RIR parameters, source-length crop, val noise, current mix.segment and predict_room averaging audible 2 s windows at 1 s hops. No saved score reuse. Historical fixed-condition results come from evaluation.json, distinct from the card's mixed validation F1 0.863745. Rows true and columns predicted dry, short, medium, long with 40 each.

| Condition | Archived accuracy / F1 | New accuracy / F1 | New confusion rows | s |
|---|---|---|---|---:|
| Quiet | 0.944 / 0.944 | 0.94375 / 0.94399989 | 40 0 0 0 / 0 40 0 0 / 0 5 35 0 / 0 2 2 36 |12.49|
| Traffic 15 | 0.838 / 0.838 | 0.81250 / 0.81182747 | 39 0 0 1 / 0 26 9 5 / 0 0 26 14 / 0 0 1 39 |14.71|
| Forest 15 | 0.869 / 0.868 | 0.88750 / 0.88644689 | 40 0 0 0 / 0 33 6 1 / 0 4 31 5 / 0 1 1 38 |15.71|

Quiet exactly matches archived counts. Traffic lost four correct decisions and forest gained three. The new offset range changes even fixed-length excerpts, consistent with these differences. Re-evaluate other noisy points before using them for this revision. No research retraining or held-out evaluation.

## Environment and checks

Windows CPU, Python 3.11.18. All three environments share Gradio 6.34.0, NumPy 2.4.6, SciPy 1.17.1, SoundFile 0.14.0, pytest 9.2.0 and Ruff 0.17.8. Voice and acoustics share scikit-learn 1.9.1 and joblib 1.6.0. Voice adds torch and torchaudio 2.8.0+cpu, SpeechBrain 1.0.3, pyworld 0.3.5, requests 2.32.5 and psutil 7.2.2. Content uses faster-whisper 1.2.1, ctranslate2 4.6.3, jiwer 4.0.0, RapidFuzz 4.0.1 and psutil 7.2.2.

No direct pin conflict seen. Installed differences in content / voice / acoustics order are FastAPI 0.168.4 / 0.168.5 / 0.168.5, httpcore2 and httpx2 each 2.18.1 / 2.18.2 / 2.18.2, setuptools 84.2.1 / 80.9.0 / 79.0.1 and Typer 0.29.5 / 0.29.5 / 0.30.1. Resolve and test one clean Day 4 lock including CPU wheels, sklearn and joblib. No combined environment or UI work in this audit.

| Command in acoustic .venv | Outcome |
|---|---|
| python -m pip check | Clean |
| python scripts/preflight.py | Ready |
| python -m pytest -q tests/acoustics -rs | 29 passed, 1 failed, 1 skipped |
| python -m pytest -q tests -rs and python -m pytest -q | Same failure and skip across 79 items, 77 passed on final run |
| python -m ruff check . and python -m ruff format --check . | Passed, 65 formatted |
| git diff --check and git status --short | Clean tracked diff, only this untracked report |

tests/acoustics/test_estimator.py:94 test_background_noise_split searches for a literal /train/ etc. in a native Windows path. Use Path(row["noise_id"]).parent.name == row["split"] for non-none entries. A separate synthetic native-path check passed all split comparisons and rendered the noisy rows. Line 24 skips because the optional source-tree artifacts folder is absent. The supplied cache, fresh-process tests and separate temporary seeding exercise cover the real assets. The requested pytest suites themselves fit disposable synthetic forests via test_estimator.py:52 in pytest temp directories. No project model was trained or replaced.

Day 4 should address the Windows assertion, install verified assets in the integration cache and retest the combined CPU environment. Preserve full playback tails and compare only first N samples. Keep research seed changes separate from app integration.
