import { Cite } from "./Sources";
const run = [
    ["Analysed (s)", "6.403", "6.403", "6.403"],
    ["Playback (s)", "6.403", "6.753", "8.803"],
    ["Speaker cosine", "Reference", "0.911", "0.719"],
    ["Room estimate", "Dry", "Short", "Long"],
    ["WER", "7.69%", "7.69%", "7.69%"],
] as const;
export function Experiment() {
    return (
        <>
            <p>
                Start both edits from the same protected recording. Identical
                settings give a repeatability check. Changing only the room
                makes a difference easier to interpret. Change pitch and noise
                together and you cannot attribute the result to either alone.
            </p>
            <figure className="pipeline">
                <figcaption>Source recording → baseline analysis</figcaption>
                <div>
                    {["A", "B"].map((s, i) => (
                        <div key={s} data-f={i * 2}>
                            <strong>↓ Variant {s}</strong>
                            <br />
                            Pitch → room → noise
                            <br />↓ Analyse again
                        </div>
                    ))}
                </div>
                Compare measurements → Export evidence
            </figure>
            <h3>Same words. Different rooms.</h3>
            <p>
                One Phase 3B/3C verification run with synthetic speech on the
                CPU workstation. The variants differ in room simulation.
            </p>
            <table>
                <thead>
                    <tr>
                        {[
                            "Measure",
                            "Source",
                            "A · Bedroom",
                            "B · Cathedral",
                        ].map((x) => (
                            <th key={x}>{x}</th>
                        ))}
                    </tr>
                </thead>
                <tbody>
                    {run.map(([name, ...values]) => (
                        <tr key={name}>
                            <th scope="row">{name}</th>
                            {values.map((v, i) => (
                                <td key={i}>{v}</td>
                            ))}
                        </tr>
                    ))}
                </tbody>
            </table>
            <figure>
                <figcaption>Playback duration · 0 to 9 seconds</figcaption>
                {["Source", "Bedroom", "Cathedral"].map((s, i) => (
                    <div className="bar" key={s} data-f={[1, 0, 2][i]}>
                        {s}
                        <meter
                            min="0"
                            max="9"
                            value={run[1][i + 1]}
                            aria-label={s + " seconds"}
                        />
                        {run[1][i + 1]} s
                    </div>
                ))}
            </figure>
            <p>
                The players retain the reverberation tail. Analysis takes only
                the first source-length window of each clip. WER stayed constant
                here while cathedral similarity fell below bedroom similarity.
                One comparison cannot predict what happens with other voices or
                rooms.
            </p>
            <details>
                <summary>What makes the comparison reproducible?</summary>
                <p>
                    A complete ZIP contains source.wav, A.wav, B.wav and
                    report.json. The report records requested settings, run ID,
                    time, available measurements, model information,
                    transcripts, reference provenance, scoring, warnings and WAV
                    SHA-256 hashes. Check completeness before comparing partial
                    runs. No speaker embedding is included.
                </p>
            </details>
        </>
    );
}
const reports =
    "https://github.com/anadhikag/PRISM/blob/1c59f2a6c26f3c08fdaf38ce862c051713803adb/reports/";
function Evidence({ path, text }: { path: string; text: string }) {
    return (
        <a target="_blank" rel="noreferrer" href={reports + path + ".md"}>
            {text} ↗
        </a>
    );
}
const scores = [
    ["Quiet", 0.944],
    ["Traffic · 15 dB", 0.8118],
    ["Forest · 15 dB", 0.8864],
] as const;
export function Research() {
    return (
        <>
            <p>
                Accuracy counts the fraction classified correctly. Macro-F1
                averages each class’s harmonic mean of precision and recall,
                giving rare classes equal weight. WER counts edits per reference
                word. Cosine compares directions. These measures answer
                different questions.
            </p>
            <h3 data-f="0">Content · two fewer errors</h3>
            <p>
                On ten LibriSpeech dev-clean recordings (146 reference words),
                tiny.en made nine errors (6.16% WER). Base.en made seven
                (4.79%). Its median warm decode took 2.675 s versus 1.316 s for
                tiny.en. The projected median for five seconds of audio was
                2.703 s, inside the four-second budget. That trade-off favoured
                base.en. <Cite ids={[8]} />
            </p>
            <p>
                Each CPU model ran three timed decodes per clip after warm-up.
                Only the first was scored. Two recordings accounted for the
                gain. This small sample of read English cannot establish
                performance in conversation.
            </p>
            <Evidence
                text="Paired CPU benchmark"
                path="content/phase1b_benchmark"
            />
            <h3 data-f="2">Voice · can a code ignore the room?</h3>
            <p>
                Recovery v2 used 448 speech takes from RAVDESS actors 01–16 for
                training and 112 from actors 17–20 for validation. Each take
                supplied a dry and synthetic wet view. A separate evaluation
                used 112 takes from actors 21–24, held out from corrected
                development but seen historically. <Cite ids={[7]} />
            </p>
            <p>
                Seed 42 dry validation macro-F1 was 0.5024 for λ = 0 and 0.4852
                for λ = 0.1. PRISM uses the baseline at epoch 26. The extra
                penalty brought paired codes closer without reliably hiding room
                information.
            </p>
            <details>
                <summary>Training objective, probes and transfer</summary>
                <p>
                    Ten WORLD, level and duration features feed a 16-unit ReLU
                    layer, an eight-dimensional code and four class logits.
                    Training averages class-weighted cross-entropy across both
                    views and adds λ times mean squared code difference. This is
                    paired consistency. There is no adversarial speaker loss in
                    this objective.
                </p>
                <p>
                    Training-only preprocessing and actor splits reduce leakage.
                    The earliest best dry validation epoch wins, so validation
                    also guides model choice. Independent probes still decoded
                    dry versus wet. Across three seeds on the same evaluation
                    actors, mean wet macro-F1 rose from 0.5088 to 0.5206 with
                    native augmentation but fell from 0.4999 to 0.4779 with the
                    production renderer. This does not establish
                    disentanglement.
                </p>
            </details>
            <Evidence text="Recovery v2" path="voice/recovery_c_results" /> ·{" "}
            <Evidence text="Transfer evaluation" path="release/phase2c/voice" />
            <h3 data-f="3">Background · simulated rooms</h3>
            <p>
                Training used 120 LibriSpeech takes from 24 speakers and four
                simulated rooms per take. A 150-tree random forest uses decay,
                spectral change, Mel-frequency cepstral coefficients (spectral
                shape) and band modulation in two-second windows one second
                apart. ESC-50 engines and horns stand in for traffic, birds and
                crickets for forest. <Cite ids={[8, 9]} />
            </p>
            <figure>
                <figcaption>
                    Independent validation · room macro-F1 · 0 to 1
                </figcaption>
                {scores.map(([label, value]) => (
                    <div key={label} className="bar" data-f="3">
                        {label}
                        <meter aria-label={label} value={value} />
                        {value.toFixed(4)}
                    </div>
                ))}
                <p>
                    40 takes from eight validation speakers × four rooms per
                    condition.
                </p>
            </figure>
            <details>
                <summary>Noise offsets and rendering checks</summary>
                <p>
                    These are the independent rerun scores. Noise offsets
                    changed from the archive. In protocol 2, matching the same
                    noise excerpt across rooms gave the original forest 0.8242
                    for traffic and 0.8570 for forest at 15 dB. Excerpt choice
                    matters.
                </p>
                <p>
                    All 60 rendering checks passed. Across 200 known mixes the
                    maximum absolute SNR error was at most 8.52 × 10⁻⁸ dB. This
                    tests calibration with access to both signals, not blind
                    estimation.
                </p>
            </details>
            <Evidence
                path="acoustics/independent_verification"
                text="Independent checks"
            />{" "}
            ·{" "}
            <Evidence
                path="acoustics/corrected_validation"
                text="Matched noise protocol"
            />
            <h3>What PRISM can and cannot tell you</h3>
            <p>
                PRISM measures how its own models respond to controlled edits.
                Recording quality and room simulation affect the scores. English
                read speech, acted emotions and small evaluation sets limit
                generalisation. Embeddings vary with conditions. Room labels are
                estimates. These tests establish neither real-room accuracy nor
                commercial device performance.
            </p>
        </>
    );
}
