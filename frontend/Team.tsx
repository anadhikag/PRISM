import type { CSSProperties } from "react";
import { Title } from "./Title";

type Profile = {
    id: string;
    name: string;
    role: string;
    work: string[];
    github: string;
    linkedin: string;
    alt: string;
};
const team: Profile[] = [
    {
        id: "anadhika",
        name: "Anadhika Goswami",
        role: "Content & Integration",
        work: [
            "Speech recognition",
            "Transcript evaluation",
            "Systems integration",
            "Deployment",
        ],
        github: "https://github.com/anadhikag",
        linkedin: "https://www.linkedin.com/in/anadhika-goswami",
        alt: "Anadhika in a black beanie and sage green with a frog",
    },
    {
        id: "joel",
        name: "Joel Anthony D'silva",
        role: "Acoustics & Interface",
        work: [
            "Acoustic classification",
            "Environmental simulation",
            "Audio rendering",
            "Workstation design",
        ],
        github: "https://github.com/joel-dsilva",
        linkedin: "https://www.linkedin.com/in/joeldsilva12/",
        alt: "Joel wearing blue headphones beside a white dog",
    },
    {
        id: "sandhya",
        name: "Sandhya S",
        role: "Voice & Speech Modelling",
        work: [
            "Speaker embeddings",
            "Prosody analysis",
            "Emotion classification",
            "Model training",
        ],
        github: "https://github.com/Sandhya1281",
        linkedin: "https://www.linkedin.com/in/sandhya-s-516619352/",
        alt: "Sandhya in a yellow sweater and red scarf with a white cat",
    },
];
export default function Team() {
    return (
        <div className="team">
            <a className="back" href="#home">
                ← Back
            </a>
            <Title text="Meet the Team" />
            <div className="profiles">
                {team.map((p, i) => (
                    <article key={p.id} style={{ "--i": i } as CSSProperties}>
                        <img
                            src={"/avatars/" + p.id + ".jpeg"}
                            alt={p.alt}
                            width="1254"
                            height="1254"
                        />
                        <h2>{p.name}</h2>
                        <strong>{p.role}</strong>
                        <ul>
                            {p.work.map((w) => (
                                <li key={w}>{w}</li>
                            ))}
                        </ul>
                        <div>
                            {(["GitHub", "LinkedIn"] as const).map(
                                (site, j) => (
                                    <a
                                        key={site}
                                        href={j ? p.linkedin : p.github}
                                        target="_blank"
                                        rel="noopener noreferrer"
                                        aria-label={site + " · " + p.name}
                                    >
                                        <svg
                                            width="18"
                                            height="18"
                                            viewBox="0 0 24 24"
                                            aria-hidden="true"
                                            fill="currentColor"
                                        >
                                            {j ? (
                                                <path
                                                    fillRule="evenodd"
                                                    d="M1 1h22v22H1z M4 9v11h3V9z M5.5 4a1.7 1.7 0 1 0 .01 0 M10 9v11h3v-6q0-2.4 2-2.4t2 2.4v6h3v-7q0-4.3-4-4.3-2 0-3 1.7V9Z"
                                                />
                                            ) : (
                                                <path d="M12 1a11 11 0 0 0-3.5 21.4v-2.8c-3.4.7-3.7-1.6-4.8-2.5 1.5-.4 2.2 1.3 3 1.3l1.9-.2.7-1.5C5 16 4 13 4.8 10L6 8.1 5.9 5l3.5 1.4a12 12 0 0 1 5.2 0L18 5l-.1 3.1c3.5 4 .7 8-3.2 8.6l.8 1.7v4A11 11 0 0 0 12 1" />
                                            )}
                                        </svg>
                                        {site}
                                    </a>
                                ),
                            )}
                        </div>
                    </article>
                ))}
            </div>
        </div>
    );
}
