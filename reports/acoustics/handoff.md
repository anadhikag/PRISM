# Member 3 handoff • acoustics

**Status: the room classifier is trained and validated on LibriSpeech dev-clean with ESC-50 stand-in
noise. The Day 5 test speakers are untouched.**

## Install and run

```sh
python -m pip install -r prism/acoustics/requirements.txt
python -m prism.acoustics.fetch --librispeech            # SHA-256 checked
python -m prism.acoustics.prepare_noise ESC-50 noise     # ESC-50 checkout
python -m prism.acoustics.fetch --noise-dir noise
python -m prism.acoustics.train
python -m prism.acoustics.evaluate
python -m prism.acoustics.smoke CONSENTED_CLIP.wav
python -m pytest -q tests/acoustics tests/e2e_audio
```

Python 3.11, scikit-learn 1.9.1, joblib 1.6.0. Results, split, confusion matrices and model SHA-256
are in [room_results.md](room_results.md). Manifest and noise hashes are written under
.cache/acoustics.

## Test counts (Linux, Python 3.11.15)

76 passed (whole repository). Classifier unit tests use synthetic bursts. Windows was not tested.

## Fixes from M1's review

prism/acoustics/fetch.py was accidentally left empty by a bad edit in an earlier patch
(member3-seed). Restored, and `python -m prism.acoustics.fetch --noise-dir DIR` /
`fetch --librispeech` work again. assets.load_noise() now also seeds from the bundled copy on
a miss, same as model.load() already did.

mix.segment() picked its starting point in the noise track using the *wet* length, which
differs per room (a longer reverb tail needs a longer noise segment). So the same seed could
start at a different point in the recording depending on the room. Fixed: the seed alone now
picks the start, and `length` only decides how much is looped from there. Same seed now gives
the same clip across every room, confirmed by test_noise_excerpt_independent_of_room_length.

render() itself never called the classifier; estimate() and render() are independent, and the
new test above and the existing render tests confirm render() works with only noise imported,
no trained model. The empty fetch.py above is the most likely reason that looked coupled.

## A model and noise folder for deployment

assets.seed_from_bundle() copies prism/acoustics/artifacts/{model,noise}/ into an empty cache, so a
fresh clone or a hosted Space that never ran train.py can still call estimate() and
render(..., noise=...). That folder is NOT in git: .gitignore blocks *.joblib, *.wav and artifacts/
on purpose, and ESC-50 is noncommercial, so its noise should not sit in a public repo anyway.
Unzip the model attached to this handoff into prism/acoustics/artifacts/ yourself (or point a
Space's build step at it, or track it with git-lfs if the team wants it in git). Running train.py
or fetch --noise-dir with your own data fills the cache first and is never overwritten by it.

## Open items

| Item | Needs |
|---|---|
| Traffic and forest noise | ESC-50 stand-ins in use. Replace with team recordings, then run prepare_noise.py or fetch --noise-dir and retrain |
| Measured RIR check | train.py --real-rir is implemented. OpenSLR 28 could not be reached from this build machine |
| Smoke run on a consented team clip | A team member's own recording. Only public clips have been used so far |
| Day 5 held-out scoring | M1's prism/content (feature/content, unmerged) and M2's prism/voice (not yet implemented) |

## Choices where the spec was silent

- "Normalize the complete RIR" means unit L2 norm. Late gain is the late L2 norm relative to the direct impulse.
- Looped noise uses a 50 ms equal-gain crossfade. The seed picks the segment.
- Noise condition and SNR (uniform 5 to 30 dB) are shared by the four rooms of each take.
- The estimator returns null room for silent audio. Scene, SNR and RT60 are always null (no scene head).
- render() raises ValueError if the wet tail would pass the 20 s analysis limit.

## Proposed shared changes (M1, Day 4)

- Add scikit-learn==1.9.1 and joblib==1.6.0 to the root requirements.txt, so CI runs the skipped tests.
- A hosted build needs the trained model and render noise copied into .cache/acoustics. Neither is in git.
