# Recovery C · validation on RAVDESS speech

**Paired consistency moved the codes closer together. Both probes still recovered dry versus wet above chance, and mean leakage increased.** Retain the seed 42 baseline provisionally for experimental emotion. This study gives no evidence for better room disentanglement.

## Design and audit

Can a consistency penalty reduce recoverable recording conditions while retaining emotion? The historical experiment reused partial identities, used a positive exponential tail and advanced the shuffle generator between runs. Its standalone probe procedure also changed the split. Historical test scores belong to a separate evaluation. Those actors have historical exposure and cannot support a claim of a never-seen benchmark.

Recovery v2 uses full take identities and 560 distinct augmentation seeds. Actors 01–16 contributed 448 training takes, actors 17–20 contributed 112 validation takes and actors 21–24 contributed none. Each source has dry and synthetic wet views with a balanced assignment of 0.35 or 1.8 s decay, seeded Gaussian reflections, a source-length crop, RMS matching and a shared peak gain. Only training pairs fit the median imputation and normalization of ten WORLD, energy and duration features.

The CPU 10 → 16 ReLU → 8 → 4 encoder minimizes mean class-weighted cross-entropy over the two views plus λ times mean squared code difference. Adam used 0.001, 32 pairs per batch and 30 epochs. Selection uses the earliest maximum dry validation macro-F1. Wet F1 measures preservation under augmentation. Comparing the two λ values on the same actors used for selection limits generalization claims.

The pinned [archive record](recovery_c/provenance.json) covers all 43 internal digests, original source and dataset. CRC, member uniqueness, development assignments, seed splits, label order, preprocessing, checkpoint hashes and selection passed. The executed notebook SHA-256 was `c6de3818ba37515257faf62af0c446f0dd71060309e2a06edd61a5cad0f1c7c3`. The repository notebook retains revision `1c7da824759c4daad8fe7807b3de25851ce76dfb` and the verified source ZIP pin.

Each λ pair matched on initialization and every epoch order. Fresh native Windows initialization differed from Colab. Replaying the same RNG draws with a single rounding of the affine transform reproduced all three archived initialization digests. All 90 epoch orders reproduced directly. CPU weights-only reloads reproduced all 112 × 2 × 4 validation logits per model with maximum absolute error zero. Recomputed confusion matrices, F1, code diagnostics and aggregate statistics agreed. Probe scores come from the verified run, without refitting probes locally.

## Results

Values in each pair show λ = 0 followed by λ = 0.1. BA is balanced accuracy.

| Seed | Epoch | Dry F1 | Wet F1 | MSE | Mean L2 | Logistic BA | Forest BA |
|---|---|---|---|---|---|---|---|
|42|26 / 29|.5024 / .4852|.4774 / .4691|.0675 / .0619|.6146 / .5851|.6116 / .6250|.6027 / .6027|
|123|30 / 30|.5177 / .5093|.5026 / .4869|.1154 / .0889|.7923 / .6954|.5714 / .5670|.5714 / .5714|
|2026|29 / 28|.5222 / .5217|.4381 / .4367|.0984 / .0768|.7040 / .6260|.6116 / .6205|.5313 / .5759|

| Mean ± sample SD across seeds | Baseline | Paired |
|---|---:|---:|
|Dry macro-F1|.514097 ± .010351|.505396 ± .018521|
|Wet macro-F1|.472713 ± .032490|.464239 ± .025425|
|Mean squared difference per dimension|.093766 ± .024284|.075852 ± .013509|
|Mean Euclidean distance per pair|.703606 ± .088852|.635506 ± .055722|
|Logistic BA|.598214 ± .023197|.604167 ± .032295|
|Forest BA|.568452 ± .035807|.583333 ± .016902|

MSE and L2 fell for each seed, by 19.10% and 9.68% respectively using ratios of means. No validation dimension had SD below 1e−5. Scale and geometry can change while the condition remains predictable. The standardized logistic probe and depth-4 balanced forest (300 trees) used both views of frozen training codes and scored validation codes against 50% chance. Neither mean improved. Dry and wet F1 both fell for all seeds. No paired wet loss exceeded the 0.02 alert threshold. Three initializations share one validation set and provide no significance claim.

![Validation macro-F1 by epoch and selected checkpoint](recovery_c/epochs.png)

[Per-run scores](recovery_c/scores.csv) · [Matched differences](recovery_c/changes.csv) · [Aggregates](recovery_c/summary.json) · [Training histories and batch hashes](recovery_c/training.json) · [Confusions, per-class, actor, intensity and representation diagnostics](recovery_c/diagnostics.json). Matrix rows are truth and columns predictions in neutral, happy, sad, angry order.

## Natural speech and application

For seed 42 on dry validation, both models predicted angry 33 times in 112 examples with 32 true angry. Per actor, baseline counts were 9, 8, 9, 7 and paired counts were 10, 7, 9, 7 out of 28 each. The baseline overpredicted neutral (32 vs 16) and never predicted it for actor 17. Baseline precision / recall was .375 / .750 neutral, .500 / .344 happy, .520 / .406 sad and .636 / .656 angry.

In a separate local diagnostic, historical and both corrected models predicted angry on all five consented recordings. Direct inference and style agreed. Duration exceeded three training SDs on every recording. Voiced fraction and mean frame energy tended higher. Median pitch was near the training geometric pitch center, with less log-pitch variation on average. No other standardized input exceeded three SDs in magnitude. This supports plausible distribution shift without identifying a causal feature. Exaggerated delivery reportedly changed predictions but was outside this diagnostic. No reference emotions, accuracy, tuning or selection used these clips.

Install with `python -m prism.voice.emotion_bundle RESULTS.zip`. Set PRISM_STYLE before startup to `recovery-v2` (default seed 42, λ 0, epoch 26), `recovery-v2-paired` (research, epoch 29) or `historical` (original λ 0.1). Selection uses the prespecified seed and across-seed emotion means. Missing optional files leave measured prosody intact. A digest mismatch fails explicitly. Evidence records the selected checkpoint and hash. Keep the experimental label.

Recheck with `python -m scripts.research.verify_c RESULTS.zip RAVDESS.zip reports/voice/recovery_c .cache/recheck-c`. Keep all audio, weights, logits, private outputs and feature shards local. Freeze the six selected checkpoints and unchanged preprocessing for any separately authorized evaluation.
