const urls = [
    "https://arxiv.org/abs/2212.04356",
    "https://github.com/SYSTRAN/faster-whisper",
    "https://opennmt.net/CTranslate2/",
    "https://arxiv.org/abs/2005.07143",
    "https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb",
    "https://github.com/JeremyCCHsu/Python-Wrapper-for-World-Vocoder",
    "https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0196391",
    "https://www.openslr.org/12/",
    "https://github.com/karolpiczak/ESC-50",
    "https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.fftconvolve.html",
    "https://www.jstage.jst.go.jp/article/transinf/E99.D/7/E99.D_2015EDP7457/_article",
];
export const references = [
    [
        "Radford et al. (2022) · Robust Speech Recognition via Large-Scale Weak Supervision",
        "Whisper architecture and training, preprint.",
    ],
    [
        "SYSTRAN · faster-whisper",
        "Runs the converted English Whisper checkpoint.",
    ],
    ["OpenNMT · CTranslate2", "CPU inference and quantisation runtime."],
    [
        "Desplanques, Thienpondt & Demuynck (2020) · ECAPA-TDNN: Emphasized Channel Attention, Propagation and Aggregation in TDNN Based Speaker Verification",
        "Architecture for learning speaker representations.",
    ],
    [
        "SpeechBrain · spkrec-ecapa-voxceleb",
        "Pretrained VoxCeleb embedding weights.",
    ],
    [
        "JeremyCCHsu · Python wrapper for WORLD",
        "Python bindings for pitch analysis and synthesis.",
    ],
    [
        "Livingstone & Russo (2018) · The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS)",
        "Acted English speech used for the experimental classifier.",
    ],
    [
        "Panayotov et al. (2015) · LibriSpeech ASR corpus",
        "Read speech for ASR validation and room simulation.",
    ],
    [
        "Piczak (2015) · ESC-50: Dataset for Environmental Sound Classification",
        "Environmental sounds used as noise proxies.",
    ],
    [
        "SciPy · scipy.signal.fftconvolve",
        "Full convolution of speech with PRISM’s own simulated impulse responses.",
    ],
    [
        "Morise, Yokomori & Ozawa (2016) · WORLD: A Vocoder-Based High-Quality Speech Synthesis System for Real-Time Applications",
        "Analysis and resynthesis for pitch edits.",
    ],
].map(([title, note], i) => ({ title, note, url: urls[i] }));
export function Cite({ ids }: { ids: number[] }) {
    return (
        <sup>
            {ids.map((n) => (
                <a key={n} href={"#how/ref-" + n} aria-label={"Reference " + n}>
                    [{n}]
                </a>
            ))}
        </sup>
    );
}
export function Sources() {
    return (
        <>
            <p>
                External methods and datasets are listed below. PRISM’s
                measurements come from the project reports linked in Research &
                Evaluation.
            </p>
            <ol>
                {references.map(({ title, note, url }, i) => (
                    <li key={url} id={"ref-" + (i + 1)} tabIndex={-1}>
                        <a href={url} target="_blank" rel="noreferrer">
                            [{i + 1}] {title} ↗
                        </a>
                        <p>{note}</p>
                    </li>
                ))}
            </ol>
            <a
                href="https://github.com/anadhikag/PRISM"
                target="_blank"
                rel="noreferrer"
            >
                PRISM source code ↗
            </a>
        </>
    );
}
