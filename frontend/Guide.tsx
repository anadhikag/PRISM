import "./guide.css";
import { useLayoutEffect, useState, useRef } from "react";
import { Title } from "./Title";
import { Overview, Science } from "./Science";
import { Experiment, Research } from "./Research";
import { Sources } from "./Sources";
const scenarios = [
    [
        "Noise robustness",
        "Dry, none, 0 st",
        "Dry, traffic at 10 dB, 0 st",
        "Does traffic mask a word?",
    ],
    [
        "Room acoustics",
        "Bedroom, none, 0 st",
        "Cathedral, none, 0 st",
        "How far does speaker similarity move?",
    ],
    [
        "Pitch sensitivity",
        "Dry, none, 0 st",
        "Dry, none, +2 st",
        "Which measurements change with pitch?",
    ],
] as const;
function Applications() {
    return (
        <>
            <h3>Would a voice command survive a noisy environment?</h3>
            <blockquote>“Set an alarm for seven tomorrow morning.”</blockquote>
            <p>
                Record the command once. Confirm the intended transcript. Start
                with a clean baseline, then add traffic. In a separate run vary
                the room. Compare word errors and speaker similarity before
                exporting each run for review.
            </p>
            <h4>Suggested experiments · no measured outcomes</h4>
            {scenarios.map(([name, a, b, question]) => (
                <div key={name} className="scenario">
                    <strong>{name}</strong>
                    <span data-f="0">A · {a}</span>
                    <span data-f="2">B · {b}</span>
                    <p>{question}</p>
                </div>
            ))}
            <h3 id="samsung">Potential Samsung research applications</h3>
            <p>
                PRISM evaluates only its own models. These proposals involve no
                access to Samsung devices, proprietary systems or production
                models, and imply no endorsement.
            </p>
            <dl>
                {[
                    [
                        "Voice assistants such as Bixby",
                        "Vary traffic level to find commands where a key number disappears from the transcript.",
                    ],
                    [
                        "Smartphones",
                        "Compare dictation in dry and hall simulations to identify words worth testing on a handset.",
                    ],
                    [
                        "Wireless earbuds",
                        "Add controlled noise and track downstream embedding changes before testing a real microphone or codec.",
                    ],
                    [
                        "Smart TVs",
                        "Try longer reflections as a proxy for distant commands. The simulation omits distance and microphone arrays.",
                    ],
                    [
                        "Smart homes",
                        "Compare a short appliance command in bedroom and hall settings to flag room-sensitive words.",
                    ],
                    [
                        "Speech accessibility",
                        "Explore sensitivity to pitch edits, then design consented studies with varied delivery. A pitch shift cannot represent a disability.",
                    ],
                ].map(([name, task]) => (
                    <div key={name}>
                        <dt>{name}</dt>
                        <dd>{task}</dd>
                    </div>
                ))}
            </dl>
            <h4>Who is PRISM for?</h4>
            <p>
                Speech researchers can examine representation drift. Interface
                developers can find fragile commands. Audio engineers can listen
                to tails. QA teams can retain hashed comparisons. Students and
                educators can check an alignment by hand.
            </p>
        </>
    );
}
const steps = [
    [
        "Capture your voice",
        "Record 1–10 seconds of clear speech with the microphone or upload a WAV. Allow microphone access and check the input device if needed. Use a quiet space and avoid clipping. Replace WAV changes the take. Clear source starts over.",
        174,
        355,
        "Source waveform, Analyse, Replace WAV and Clear source",
    ],
    [
        "Analyse and confirm",
        "Choose Analyse. Inspect the raw transcript, speaker reference, pitch and energy, and estimated room. Correct Reference text to match the spoken words and choose Confirm reference. Without confirmation you get ASR disagreement for variants.",
        550,
        485,
        "Speech factors and Confirm reference below Reference text",
    ],
    [
        "Set up A and B",
        "In Controlled edits choose Room, Background and Pitch · semitones (−3 to +3). Traffic or Forest activates Target SNR · dB (5–30). Keep all but one control equal. Reset A or Reset B restores that variant’s defaults. Choose Generate variants.",
        1047,
        472,
        "Bedroom and cathedral controls with no noise, unchanged pitch and Generate variants",
    ],
    [
        "Listen and compare",
        "Play Source, Variant A and Variant B. Compare word errors, speaker cosine, pitch drift, room estimates and playback duration. Open Raw ASR to inspect a difference. Treat multi-factor runs as exploratory.",
        1526,
        707,
        "Three players and word alignments for the same confirmed sentence",
    ],
    [
        "Export the evidence",
        "Open Research results and export. Select Prepare evidence ZIP, then Download ZIP. Check the WAV files and report.json for the settings, measurements, reference and hashes. Audio and transcripts may be sensitive. Share only with permission.",
        2225,
        408,
        "Comparison measurements and evidence ZIP controls",
    ],
] as const;
function Start() {
    return (
        <>
            <p>
                Follow this synthetic speech run in the Gradio workstation.
                Select any image to inspect the original capture.
            </p>
            {steps.map(([title, text, top, height, alt], i) => (
                <article key={title}>
                    <h4>
                        {i + 1} · {title}
                    </h4>
                    <p>{text}</p>
                    <a
                        className="capture"
                        href="/workstation.png"
                        target="_blank"
                        rel="noreferrer"
                        style={{ aspectRatio: 1068 / height }}
                    >
                        <img
                            loading="lazy"
                            style={{ top: (-top / height) * 100 + "%" }}
                            src="/workstation.png"
                            alt={alt}
                        />
                    </a>
                </article>
            ))}
            <a className="lab" href={import.meta.env.VITE_LAB_URL || "/studio"}>
                Enter the Lab →
            </a>
        </>
    );
}
const chapters = [
    ["overview", "Overview"],
    ["science", "The Science"],
    ["experiment", "The Experiment"],
    ["research", "Research & Evaluation"],
    ["applications", "Applications"],
    ["start", "Quick Start"],
    ["references", "References"],
] as const;
export default function Guide({
    view,
    reduced,
}: {
    view: string;
    reduced: boolean;
}) {
    const [active, set] = useState(0);
    const first = useRef(true);
    useLayoutEffect(() => {
        const nodes = chapters.map(([id]) => document.getElementById(id)!);
        function track() {
            let index = 0;
            nodes.forEach((n, i) => {
                if (n.getBoundingClientRect().top <= 130) index = i;
            });
            set(index);
        }
        track();
        window.addEventListener("scroll", track, { passive: true });
        return () => window.removeEventListener("scroll", track);
    }, []);
    useLayoutEffect(() => {
        const chapter = view.split("/")[1];
        const node = chapter ? document.getElementById(chapter) : null;
        if (node) {
            node.scrollIntoView({
                behavior: reduced || first.current ? "instant" : "smooth",
            });
            node.focus({ preventScroll: true });
        } else window.scrollTo(0, 0);
        first.current = false;
    }, [view, reduced]);
    useLayoutEffect(() => {
        const link = document.querySelector<HTMLElement>(
            ".rail [aria-current]",
        );
        if (link) link.parentElement!.scrollLeft = link.offsetLeft - 35;
    }, [active]);
    return (
        <div className="guide">
            <header>
                <a className="back" href="#home">
                    ← Back
                </a>
                <select
                    aria-label="Jump to chapter"
                    className="jump"
                    value={chapters[active][0]}
                    onChange={(event) => {
                        const id = event.target.value;
                        if (view === "#how/" + id)
                            document
                                .getElementById(id)
                                ?.scrollIntoView({
                                    behavior: reduced ? "instant" : "smooth",
                                });
                        else location.hash = "how/" + id;
                    }}
                >
                    {chapters.map(([id, name], i) => (
                        <option key={id} value={id}>
                            0{i + 1} {name}
                        </option>
                    ))}
                </select>
                <nav className="rail" aria-label="Chapters">
                    {chapters.map(([id, name], i) => (
                        <a
                            key={id}
                            href={"#how/" + id}
                            aria-current={active === i ? "location" : undefined}
                            onClick={() => {
                                if (view === "#how/" + id)
                                    document
                                        .getElementById(id)
                                        ?.scrollIntoView({
                                            behavior: reduced
                                                ? "instant"
                                                : "smooth",
                                        });
                            }}
                        >
                            0{i + 1} {name}
                        </a>
                    ))}
                </nav>
            </header>
            <div className="reading">
                <Title text="How It Works" />
                {chapters.map(([id, name], i) => (
                    <section tabIndex={-1} id={id} key={id}>
                        <h2>
                            <span>0{i + 1}</span>
                            {name}
                        </h2>
                        {
                            [
                                <Overview reduced={reduced} />,
                                <Science />,
                                <Experiment />,
                                <Research />,
                                <Applications />,
                                <Start />,
                                <Sources />,
                            ][i]
                        }
                    </section>
                ))}
            </div>
        </div>
    );
}
