# Independent development

Follow the [platform setup](../README.md) in a separate Python 3.11 environment per module. Start with python scripts/preflight.py. Replace MODULE below with content, voice or acoustics.

```sh
python -m pip install -r prism/MODULE/requirements.txt
python -m pytest -q tests/MODULE
```

Pin new packages only in your module requirements. Check CPU wheel compatibility and record revisions and licences. No sibling imports. Tests can request one_second, five_seconds, ten_seconds, stereo_48k, silence, near_silence, short, long, nonfinite, invalid_shape, out_of_range, pitched or seeded_noise. Inject tests/contract/doubles.py through pipeline.Modules in tests only. Mark real model tests model, long runs slow and cross-module checks integration. Select explicitly with python -m pytest -m model or override the default with -m "model or integration or slow".

## Day 3 handoff

After implementing the entry points, run python -m prism.MODULE.fetch explicitly, then python -m prism.MODULE.smoke from a fresh process with a consented local clip. Both commands currently signal pending work. Use config.model_cache(MODULE) under .cache, verify SHA-256 and pin revisions. Load weights once per process. Keep private data local. For later Kaggle or Colab training use the same split IDs, seeds and module pins and persist manifests separately from temporary storage.

Reserve the final two hours for fixes. Sign off the module checklist in reports/MODULE/handoff.md with install and run commands, pins, test counts, real input ID, safe output summary, runtime, hashes and limitations. Skipped model tests remain open. Owners retain failing core checks.

For later Spaces staging, M1 pins the tested Gradio SDK, Python 3.11 and app.py, serializes requests and verifies cold startup without persistent cache. Prefer live if all three warm five-second comparisons complete within 20 seconds each. Otherwise check local CPU or label a read-only replay “Precomputed example” and verify offline.
