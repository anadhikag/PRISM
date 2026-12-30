import { useState } from "react";
import { Optics } from "./Optics";
import { Words, Angle, Pitch, Room } from "./Demos";
import { Cite } from "./Sources";
export const factors = [
    [
        "Content",
        "What was said?",
        "The transcript records recognised words. With a confirmed reference, word error rate counts edits. A passing car might obscure “seven”.",
    ],
    [
        "Speaker",
        "How similar are the speaker representations?",
        "A cosine score compares each edit with the source. Reflections can change the score even when the talker stays the same.",
    ],
    [
        "Style",
        "How was the speech delivered?",
        "Median pitch, pitch movement, energy and duration describe delivery. A question may rise in pitch towards its end.",
    ],
    [
        "Background",
        "What acoustic characteristics are present?",
        "A room classifier estimates how long reflections persist. A cathedral simulation might produce a long-room estimate.",
    ],
] as const;
export function Overview({ reduced }: { reduced: boolean }) {
    const [index, set] = useState(0);
    const [name, question, detail] = factors[index];
    return (
        <>
            <h3>
                What makes two recordings of the same sentence sound different?
            </h3>
            <p>
                Say it in a quiet bedroom, beside traffic and inside a
                cathedral. The words stay the same. A passing engine can mask a
                consonant. Reflections can blur the next syllable. Will a
                machine still hear the same words and recognise the same vocal
                characteristics?
            </p>
            <p>
                PRISM lets you change one recording and compare what its models
                measure. The four paths are ways of analysing the same speech,
                not separate audio tracks.
            </p>
            <div className="flow">
                Record → Analyse → Modify → Compare → Export
            </div>
            <div className="optic">
                <Optics intro={false} reduced={reduced} />
            </div>
            <div className="choices factors">
                {factors.map(([s], i) => (
                    <button
                        data-f={i}
                        key={s}
                        onClick={() => set(i)}
                        aria-pressed={i === index}
                    >
                        {s}
                    </button>
                ))}
            </div>
            <div data-f={index} aria-live="polite">
                <h4>{question}</h4>
                <p>{detail}</p>
                <a href={"#how/" + name.toLowerCase()}>Explore {name} ↓</a>
            </div>
        </>
    );
}
export function Science() {
    return (
        <>
            {factors.map(([name], i) => (
                <article
                    tabIndex={-1}
                    key={name}
                    id={name.toLowerCase()}
                    data-f={i}
                >
                    <h3>{name}</h3>
                    {[<Content />, <Speaker />, <Style />, <Background />][i]}
                </article>
            ))}
        </>
    );
}
function Content() {
    return (
        <>
            <p>
                Automatic speech recognition (ASR) turns sound into text.
                Whisper reads a log-Mel spectrogram, a map of sound energy
                across perceptually spaced frequency bands over time. Its
                encoder learns patterns in this map. Its decoder predicts
                successive text tokens from those patterns and the preceding
                text. <Cite ids={[1]} />
            </p>
            <div className="flow">
                Audio → log-Mel map → encoder → decoder → transcript → alignment
            </div>
            <p>
                PRISM runs English base.en through Faster-Whisper and
                CTranslate2 on two CPU threads with INT8 computation and beam
                size one. It keeps the raw transcript when you edit the
                reference. <Cite ids={[2, 3]} />
            </p>
            <h4>Count edits against known words</h4>
            <p>
                Word error rate (WER) counts substitutions (S), deletions (D)
                and insertions (I) in a minimum-edit alignment. N is the
                reference word count. Additional words can push the rate above
                100%.
            </p>
            <code>WER = (S + D + I) / N × 100%</code>
            <Words />
            <details>
                <summary>How does PRISM decide what counts?</summary>
                <p>
                    Scoring normalises Unicode to NFC, lowercases text,
                    standardises apostrophes, preserves internal apostrophes and
                    separates words at other punctuation. The raw text stays
                    available. A confirmed reference supplies the intended
                    words. Otherwise variants are compared to source ASR as
                    disagreement. Two recognisers can agree on a wrong word.
                </p>
                <p>
                    Several alignments can tie. In the four-substitution example
                    PRISM aligns “the lazy dog” with “lazy dogs today” as three
                    replacements, in addition to brown → red.
                </p>
            </details>
        </>
    );
}
function Speaker() {
    return (
        <>
            <p>
                A speaker embedding compresses a variable-length utterance into
                a fixed list of numbers. PRISM uses SpeechBrain’s pretrained
                VoxCeleb ECAPA-TDNN to produce a 192-dimensional vector for each
                recording. It compares each variant with the source.{" "}
                <Cite ids={[4, 5]} />
            </p>
            <details>
                <summary>Inside the network</summary>
                <p>
                    Temporal convolutions combine neighbouring speech frames.
                    Channel attention weights useful features, and aggregation
                    combines information from several depths. Attentive
                    statistics pooling summarises a sequence using weighted
                    means and spreads to produce a fixed-size representation.
                </p>
            </details>
            <h4>Direction carries the comparison</h4>
            <code>cos θ = (a · b) / (‖a‖ × ‖b‖)</code>
            <p>
                Divide the dot product by both lengths. Smaller angles mean
                closer directions, from −1 for opposite vectors to +1 for
                alignment. The illustration uses two dimensions and no model
                data.
            </p>
            <Angle />
            <p>
                Noise, speech content and the room can move an embedding. A high
                score cannot establish identity. PRISM applies no universal
                identity threshold and exports no speaker vectors.
            </p>
        </>
    );
}
function Style() {
    return (
        <>
            <p>
                Prosody is the rhythm, stress and pitch movement of speech.
                Fundamental frequency (F0) tracks vocal-fold vibration in voiced
                regions. PRISM reports median voiced F0, a contour, root mean
                square (RMS) level in decibels relative to full scale and
                duration. Silence and unvoiced sounds have no meaningful voiced
                pitch.
            </p>
            <code>Drift = 12 × log₂(f₂ / f₁) semitones</code>
            <p>
                Compare variant and source median frequencies. An octave doubles
                frequency. To request a shift of s semitones multiply voiced
                frequencies by 2<sup>s/12</sup>. Reanalysis can differ from that
                request.
            </p>
            <Pitch />
            <details>
                <summary>How WORLD edits pitch</summary>
                <p>
                    Through pyworld, DIO estimates F0 and StoneMask refines it.
                    CheapTrick describes the spectral envelope and D4C the
                    aperiodic component. WORLD resynthesises with the shifted
                    contour. Resynthesis itself can affect measurements.{" "}
                    <Cite ids={[6, 11]} />
                </p>
            </details>
            <h4>Experimental emotion labels</h4>
            <p>
                A small classifier learns happy, sad, angry and neutral labels
                from acted RAVDESS speech. It cannot establish how someone
                feels. Both corrected seed-42 models returned angry on all five
                unlabelled natural-speech checks. <Cite ids={[7]} />
            </p>
            <a href="#how/research">Inspect training and limitations ↓</a>
        </>
    );
}
function Background() {
    return (
        <>
            <p>
                A room impulse response describes how a short sound arrives
                directly, bounces off surfaces and decays into reverberation.
                Convolution adds a scaled, delayed copy of speech at each
                response sample. PRISM simulates the response and performs full
                convolution before adding traffic or forest noise. Dry adds no
                reflections and cannot undo an existing room.{" "}
                <Cite ids={[10]} />
            </p>
            <Room />
            <code>SNR (dB) = 10 × log₁₀(Psignal / Pnoise)</code>
            <p>
                Signal-to-noise ratio (SNR) compares powers. Power scales with
                squared RMS, so the equivalent expression uses 20 × log₁₀ of the
                RMS ratio. PRISM sets noise RMS to reverberant speech RMS × 10
                <sup>−SNR/20</sup> over the source-length window before peak
                limiting.
            </p>
            <details>
                <summary>From simulation to room estimate</summary>
                <p>
                    The renderer combines direct sound with taps at 12 and 29 ms
                    and a seeded Gaussian tail beginning at 30 ms. The late
                    amplitude envelope drops 60 dB over the nominal decay time.
                    The schematic rays illustrate reflection rather than a
                    measured space.
                </p>
                <p>
                    A random forest averages window probabilities to estimate
                    dry, short, medium or long from audio alone. These
                    correspond to dry, bedroom, hall and cathedral training
                    conditions. It does not measure an arbitrary source’s noise
                    scene, SNR or reverberation time (RT60).
                </p>
            </details>
        </>
    );
}
