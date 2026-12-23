# Ownership

| Owner | Days 1–3 | Add from Day 4 |
|---|---|---|
| M1 · content and UI | app.py, prism/content/**, prism/ui/**, tests/content/**, tests/contract/**, reports/content/** | pipeline.py, config.py, requirements.txt, README.md, replay.py, scripts/release/**, tests/integration/**, reports/release/** |
| M2 · voice | prism/voice/**, tests/voice/**, reports/voice/** | tests/e2e_voice/**, reports/eval_voice/**, docs/PRISM.pptx |
| M3 · acoustics | prism/acoustics/**, tests/acoustics/**, reports/acoustics/** | tests/e2e_audio/**, reports/eval_audio/**, THIRD_PARTY.md, docs/architecture/**, asset manifest and redistribution notes |

All unassigned paths remain shared and read-only during Days 1–3. This includes contracts.py, config.py, pipeline.py, pyproject.toml, both root requirements files, tests/conftest.py, tests/foundation/**, CI and shared documentation. UI hooks in prism/ui belong to M1 alongside app.py. Record proposed interface changes in the owner's report and continue with local adapters or fixtures. Coordinate changes outside the expanded scope.

## Integration gates

- Day 4 • M1 locks a clean CPU environment, connects real modules, checks exact bypass, replacement, reset, session isolation and missing models, then stages a CPU Space. M2 checks +2 semitones against an unshifted WORLD resynthesis. M3 checks tails, equal-length analysis, traffic vs forest at 15 dB and restoration with noise off. Block release on stale results, hidden fallback or invalid WAVs.
- Day 5 • Freeze before testing. M1 and M3 score up to 40 unseen dev-clean takes across four rooms on the first N samples. Report corpus WER, median cosine and absolute pitch drift, valid counts, room macro-F1 and confusion matrix. Separate measured RIRs. M2 probes frozen dry/wet codes with logistic regression and depth-4 forest, both views on unseen actors, then separate M3 transfer. Report both balanced accuracies, dry/wet emotion macro-F1 and paired distance for both losses. Flag wet macro-F1 drops over 0.02. Save scores.csv, split IDs, hashes and worst example. Never tune on test. Measure cold and three warm runs and choose delivery.
- Day 6 • Freeze features. M1 records the walkthrough, M2 prepares slides and M3 documents architecture, assets and reproduction.
- Day 7 • Rebuild, verify signed-out links on a second device and review submission requirements.
