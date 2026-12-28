# Phase 2C · What survived a room change?

**The room label was easy to recover in quiet production examples. Speech recognition and speaker similarity still changed.** On 40 readings the strongest production reverb raised word error by 3.75 percentage points. Median pitch drift stayed under 0.30 semitones for each preset, with larger individual errors. These are changes in analyzer outputs, not proof that a listener would hear a different identity or pitch.

## Production presets on reserved speech

The [frozen protocol](protocol.md) uses eight reserved dev-clean speakers with five fixed takes each. Every take contributes the same official reference to each room. Whisper, ECAPA, WORLD and both room classifiers analyze exactly the first N samples independently. Playback includes the full tail. The dry comparison uses the same waveform, so its perfect cosine and zero drift are controls. All 160 observations were valid for each measure, with zero unavailable. The 587 reference words per room repeat across conditions.

| Room | Hits | Substitutions | Deletions | Insertions | Hypothesis words | Corpus WER | Median cosine | Median absolute drift (st) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dry |557|26|4|3|586|5.62%|1.000|0.000|
| Bedroom |552|30|5|6|588|6.98%|.933|.201|
| Hall |545|34|8|3|582|7.67%|.899|.299|
| Cathedral |539|42|6|7|588|9.37%|.865|.287|
| All views |2193|132|23|19|2344|7.41%|.921|.146|

The worst individual WER was 40% in cathedral on `652bd033b3dd`. The lowest cosine was .7614 on cathedral `54ada6bd1158`. The greatest drift was 3.1014 semitones on hall `5068d97874df`. Aliases map only to public corpus IDs. No personal examples enter these estimates.

Both forests achieved 156/160 correct and .97499 macro-F1. Constant-class baselines are .25 accuracy and .10 macro-F1. The two aggregate confusion matrices coincide. Rows are true classes, columns predicted counts.

| Truth | Dry | Short | Medium | Long | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dry |40|0|0|0|1.000|1.000|1.000|
| Short |0|40|0|0|.952|1.000|.976|
| Medium |0|2|38|0|.950|.950|.950|
| Long |0|0|2|38|1.000|.950|.974|

## Controlled robustness grid

The separate classifier-only experiment varies decay and reflection gain according to the original manifest. Its quiet condition is harder than the fixed production examples. Both forests received the same 1,760 waveforms. For each source, test-only noise phase and source stayed fixed across four rooms and five levels. All normalized residual and SNR checks passed. No measured RIR was available in the supplied assets. These results concern simulated rooms only.

![Accuracy and macro-F1 on identical waveforms](rooms.png)

| Population, equal-weight mean across 11 conditions | Original accuracy | Candidate accuracy | Original macro-F1 | Candidate macro-F1 |
|---|---:|---:|---:|---:|
| Prior validation |.82216|.82330|.82285|.82255|
| Reserved |.83068|.83182|.82365|.82479|

The candidate gained .00114 mean macro-F1 on reserved speakers. Traffic at 5 dB was worst for both (.5133 vs .5256). Forest at 15 dB fell from .8766 to .8567, whereas forest at 30 dB rose from .8713 to .8910. The evidence supports room recognition above the majority baseline. It does not establish a consistent advantage for corrected training. Only eight speakers and two held-out background mixtures contribute, and repeated conditions are dependent. Keep the original application classifier and the methodologically controlled candidate distinct.

## Evidence

- [Per-view measurements](scores.csv), [per-room counts and extremes](content.csv), [split identifiers](speech_split.json)
- [Condition metrics](conditions.csv), [individual grid predictions](grid.csv), [full confusion and class data](speech.json)
- [Voice study](voice.md), [machine-readable freeze](freeze.json), [prior validation](../../acoustics/corrected_validation.md)

Speech execution used commit ff1570a. An independent check reconstructed WER counts, classifier confusion totals, macro-F1, medians, reference lengths and all playback lengths. The private local replay ZIP passed CRC validation. The subsequent transfer input correction changed only the voice evaluator digest.
