# Member 2 • Speaker, pitch and paired learning

Read the root AGENTS.md and docs/OWNERSHIP.md first. The following Round 2 work starts after Phase 0.

Research question Can a small style encoder keep expressive information while revealing less
about the recording environment? Compare two runs that differ only in the consistency loss.
Write access prism/voice/**, tests/voice/**, reports/voice/**. From Day 4 add
tests/e2e_voice/**, reports/eval_voice/** and docs/PRISM.pptx. Use your own augmentation
code in train.py. No dependency on M3.

## Day 1  /  Extract and pair

Use speechbrain/spkrec-ecapa-voxceleb in eval mode with matched CPU torch and torchaudio. Pass
[1,N] to encode_batch, flatten and L2-normalize. In prosody.py run pyworld.dio, stonemask, cheaptrick
and d4c on float64 audio, 10 ms hop. Return median voiced F0, unvoiced nulls, duration and 20
log10(max(RMS, 1e−8)).
Use RAVDESS Audio_Speech_Actors_01-24.zip for permitted noncommercial experiments. Parse the
seven filename fields. Keep emotion codes 01/03/04/05. Split actors 01–16 train, 17–20 validation,
21–24 test before augmentation. Pair each dry take with a seeded 0.35 s or 1.8 s decay, balanced per
label. Use the formula on page 6 with disjoint seeds. Trim wet copies to source length.

## Day 2  /  Train and edit

Use mean, SD and 10th/90th percentiles of voiced log F0 and frame log RMS, plus voiced fraction and
duration. Median-impute and standardize from train only. Fit a PyTorch 10 to 16 ReLU to 8 to 4
classifier. Save the 8-D code z. Use class-weighted cross-entropy averaged over both views plus
lambda × mean((z_dry − z_wet)²).
Run lambda = 0 and 0.1 from the same initialization, seed 42, Adam 0.001, batch 32 pairs, up to 30
epochs. Select by validation macro-F1. Save preprocessing, label order and weights. In modify(),
multiply voiced F0 by 2^(semitones/12), resynthesize with WORLD, trim/pad to N and peak-limit.
Bypass zero exactly.

## Day 3  /  Verify before integration

Voice Check 192 finite values, norm within 1e−4 and self-cosine above 0.999. Compare
same-actor and different-actor pairs matched by statement and emotion. Report
distributions, including overlap.
Pitch Zero is bit-identical. A +2 edit on voiced speech should move median F0 by 2 ± 0.5
semitones. No voiced frames yields null pitch and a disabled edit.
Learning Assert actor and seed separation. Reload both checkpoints and reproduce
validation logits within 1e−5. Run the page 7 probe on validation first. If labels are
unavailable, keep measured prosody and disclose the missing experiment.
