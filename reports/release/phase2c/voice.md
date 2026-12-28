# Phase 2C · Does the voice code hide reverberation?

**Paired learning moved dry and wet codes closer together. Room information was still recoverable, and emotion preservation depended on the renderer.** This does not establish successful disentanglement.

## Population and controls

RAVDESS actors 21–24 supplied 112 eligible takes. Sandhya's original experiment had historical exposure to these actors. They were held out from corrected development, but cannot be described as historically untouched. All six heads, train-fitted processors, class orders and validation-selected epochs were fixed before scoring. No recording was excluded. The three initializations share the same four actors, so sample SD describes seed variability only. No significance claim follows.

For each checkpoint we fitted the logistic and depth-4 forest dry/wet probes exclusively on native training codes from actors 01–16. The standardizer also used training codes only. The transfer run repeated those deterministic fits with the identical training inputs. Only the wet evaluation renderer changed. See the [protocol](protocol.md) for decay assignment, seeds and level treatment. The comparison combines a renderer change with different level and long-decay treatment. It cannot isolate any one cause.

## Reserved results

Mean ± sample SD over seeds 42, 123 and 2026. BA denotes balanced accuracy. Lower probe BA toward .50 indicates less recoverable information for that probe.

| Metric | Native λ 0 | Native λ .1 | Transfer λ 0 | Transfer λ .1 |
|---|---:|---:|---:|---:|
| Dry emotion macro-F1 |.4820 ± .0407|.4631 ± .0442|.4820 ± .0407|.4631 ± .0442|
| Wet emotion macro-F1 |.5088 ± .0090|.5206 ± .0232|.4999 ± .0170|.4779 ± .0239|
| Paired latent MSE |.09247 ± .02673|.07815 ± .01669|.09522 ± .02662|.07954 ± .01743|
| Mean pair L2 |.7202 ± .1063|.6630 ± .0691|.7327 ± .1043|.6707 ± .0705|
| Logistic BA |.6235 ± .0358|.6116 ± .0293|.6280 ± .0380|.6146 ± .0290|
| Forest BA |.5536 ± .0387|.5625 ± .0236|.5610 ± .0482|.5685 ± .0390|

![Frozen six-checkpoint results on both renderers](voice.png)

- Paired MSE and mean L2 fell in all six matched comparisons. No code dimension had pooled SD below 1e−5. Mean code norm changed from 2.335 to 2.302 native and 2.332 to 2.298 transfer. These diagnostics rule out constant dimensions under the specified check, without establishing invariance.
- Logistic BA fell for all seeds, by .0119 native and .0134 transfer on average. Mean forest BA rose by .0089 and .0074 respectively. Both probes remained above chance on average.
- Dry emotion F1 declined for all seeds (mean −.0190). Native wet F1 rose .0117 on average, with no drop exceeding .02. **Transfer wet F1 fell .0219**, crossing the preset threshold. Seed 42 dropped .0394 and seed 123 dropped .0237. Seed 2026 dropped .0027.
- For the fixed application model (seed 42, λ 0, epoch 26), dry F1 was .5283, native wet .4991 and transfer wet .5124. The largest native distance for this model occurred on public take `03-01-05-01-02-02-23`. All worst-pair IDs are recorded per checkpoint. The endpoint remains experimental. These acted recordings cannot establish accuracy for spontaneous speech.

## Prior validation, separate population

Actors 17–20 were used for selection. [Development results](../../voice/recovery_c_results.md) showed baseline → paired dry F1 .5141 → .5054, wet F1 .4727 → .4642, logistic BA .5982 → .6042 and forest BA .5685 → .5833. The wet F1 and logistic directions changed on the native reserved population. The distance reduction persisted. No checkpoint or design was selected from reserved results.

## Verification and evidence

The isolated 1.7.2 probe dependency reproduced all six development logits and both probe scores exactly. The first reserved extraction stopped before model scoring on a resampling overshoot. The [documented correction](protocol.md) was tested and committed at 502a6c0 before a fresh extraction. Two of 112 transfer inputs needed peak conditioning. Native processing stayed unchanged. No partial results were combined.

[Per-run scores](voice_scores.csv) · [Matched differences and flags](paired_changes.csv) · [Native diagnostics](native.json) · [Transfer diagnostics](transfer.json) · [Split and seed IDs](voice_split.json) · [Speech evaluation](README.md)

The two diagnostic files include per-class metrics, truth-row confusion matrices in neutral, happy, sad, angry order, actor and intensity breakdowns, coordinate variances, means and sample SDs including paired differences. Rebuild the tables and figures with `python -m scripts.release.phase2c_summary` on Windows with Arial and Pillow after completing both guarded evaluators.
