# Controlled room validation · protocol 2

**Freeze the corrected forest as the research candidate. Keep the original forest active in the application.** Mean macro-F1 across the 11 validation conditions was .82285 original and .82255 corrected. The small mean change hides a gain of .04189 under traffic at 10 dB and losses of .02997 under forest at 5 dB and .02022 under traffic at 15 dB.

![Room macro-F1 and change for each matched condition](controlled_v2/comparison.png)

## What changed

Historical training and evaluation selected noise with a room-specific seed. Their scores describe different excerpts. Here both classifiers receive the same newly rendered waveform for every validation example. The historical evaluation file remains untouched. The live renderer and the production room weights are unchanged.

The pinned original manifest supplies the exact first five eligible 3–8 s takes per speaker, room seeds, simulated decay variation (±15%), late gains (0.3–0.6), training scenes and requested SNRs. Protocol 2 adds the first eight bytes of SHA-256 over UTF-8 `noise-v2/{split}/{source}` as an unsigned big-endian seed. A single track and starting sample serve all four room crops and all levels of that scene for the take. Each crop has the first N source samples' length. Independent gains match wet-to-noise RMS on N before peak limiting. Every noisy residual passed a 0.000001 dB tolerance and matched the shared unit-RMS excerpt within 1e−8 per sample.

The archive has 24 training, 8 validation and 8 reserved speakers. Training used 120 takes and 480 room variants. Validation used 3576, 3752, 3853, 5338, 5536, 5694, 5895 and 6241, with 40 takes, 160 variants per condition and 1,760 predictions per classifier. Only metadata was checked for the reserved speakers. Speaker, take, RIR and noise hashes were disjoint across splits. The development manifest contains no reserved rows.

For an independent provenance check, ESC-50 revision `33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6` supplied metadata SHA-256 `ca660da60191a97de289983a05821c9382d852a38a2ba8428980816b68cf6246`. The existing prepare_noise assignment grouped 71 traffic and 69 forest original IDs with no intersection. Rebuilding only training and validation from Git-verified inputs (42/15 traffic and 41/17 forest clips respectively) reproduced all four track SHA-256 values exactly. No source ID crossed splits. These are stand-ins for local research. Redistribution clearance remains separate.

## Frozen fit and evidence

The balanced 150-tree Random Forest used minimum leaf size 5, seed 42 and one job. The 2,284 training windows used feature v2, 2 s windows, 1 s hops, retained tails, decay slopes, spectral flux, MFCC 1–13 means and SDs, band decay and modulation. Inference averages audible window probabilities. The candidate passed isolated reload through the production loader. The [model card](controlled_v2/candidate.json) records software, configuration, data, manifest, track and source hashes.

| Condition | Original accuracy | Corrected accuracy | Original F1 | Corrected F1 |
|---|---:|---:|---:|---:|
|Quiet|.9438|.9563|.9440|.9563|
|Traffic 5|.6000|.6000|.6079|.6069|
|Traffic 10|.7000|.7438|.7007|.7426|
|Traffic 15|.8250|.8063|.8242|.8040|
|Traffic 20|.9125|.9125|.9121|.9121|
|Traffic 30|.9375|.9438|.9380|.9442|
|Forest 5|.6438|.6250|.6460|.6160|
|Forest 10|.7625|.7625|.7583|.7589|
|Forest 15|.8563|.8438|.8570|.8440|
|Forest 20|.9125|.9125|.9131|.9129|
|Forest 30|.9500|.9500|.9500|.9502|
|Mean|.8222|.8233|.8228|.8226|

SNR in dB. F1 is macro-averaged. Every condition exceeded the fixed majority baseline of .25 accuracy and .10 macro-F1. Traffic at 5 dB was worst for both, each making 64 errors and predicting long 98 times for 40 true long examples. Forest at 15 dB also declined by .0130 F1. These repeated conditions share speakers and utterances. They provide no independent replication or evidence of overall superiority.

[Condition scores and differences](controlled_v2/scores.csv) · [Paired predictions](controlled_v2/predictions.csv) · [Errors, prediction counts, precision, recall and confusion matrices](controlled_v2/validation.json). Rows are actual and columns predicted in dry, short, medium, long order.

Run `python -m prism.acoustics.controlled BUNDLE.zip dev-clean.tar.gz NEW_CACHE NEW_REPORT_DIR` from the repository with the pinned original classifier installed. Use new paths. There is no reuse of cached predictions or training features. The protocol digest includes the manifest, noise hashes, grid, implementation hashes, versions and forest settings. Changed input archives fail closed. The local freeze under `.cache/room-controlled-v2` includes model, manifest, card and file digests.

For later review retain candidate `435e3498bec1cabe88e7e12dba44ccf09c50e62cbfc40c64132fb90cab5447f3` and comparator `732f32f4aa0e71ca0988f3f0d662658ec7cdafe921cf0e65a721099f1ece2148`. Proposed final evaluation uses the eight reserved speakers, five frozen takes each, the same four rooms and 11 conditions with test-only tracks and split-specific seeds. No held-out result is reported here.
