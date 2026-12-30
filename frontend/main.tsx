import { flushSync } from "react-dom";
import { useLayoutEffect, useState, useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";
import { Optics } from "./Optics";
import "./style.css";

const letters = [
    [254, 255, 195, 195, 255, 254, 192, 192, 192],
    [254, 255, 195, 195, 254, 252, 206, 199, 195],
    [63, 63, 12, 12, 12, 12, 12, 63, 63],
    [127, 255, 192, 254, 127, 3, 3, 255, 254],
    [195, 231, 255, 255, 219, 195, 195, 195, 195],
];
function Wordmark() {
    return (
        <h1>
            <span className="sr-only">PRISM</span>
            <svg
                viewBox="0 0 42 9"
                aria-hidden="true"
                shapeRendering="crispEdges"
            >
                {letters.map((rows, i) => (
                    <g
                        key={i}
                        transform={`translate(${[0, 9, 16, 25, 34][i]} 0)`}
                    >
                        {rows.flatMap((row, y) =>
                            Array.from({ length: 8 }, (_, x) =>
                                row & (128 >> x) ? (
                                    <rect
                                        key={8 * y + x}
                                        x={x}
                                        y={y}
                                        width="1"
                                        height="1"
                                        fill={y === 8 ? "#c4d4ec" : "#f1f6ff"}
                                        style={{
                                            animationDelay: `${3000 + i * 105 + ((x * 13 + y * 17) % 29) * 9}ms`,
                                        }}
                                    />
                                ) : null,
                            ),
                        )}
                    </g>
                ))}
            </svg>
        </h1>
    );
}
const motion = matchMedia("(prefers-reduced-motion: reduce)");
const key = "prism-intro";
function shouldPlay() {
    if (location.hash || motion.matches) return false;
    try {
        return !sessionStorage.getItem(key);
    } catch {
        return true;
    }
}
function route() {
    return ["#how", "#team"].includes(location.hash) ? location.hash : "";
}
function App() {
    const [intro, setIntro] = useState(shouldPlay);
    const [reduced, setReduced] = useState(motion.matches);
    const [view, setView] = useState(route);
    const main = useRef<HTMLElement>(null);
    useLayoutEffect(() => {
        if (!intro) return;
        const section = main.current!.querySelector("section")!;
        const align = () =>
            section.style.setProperty(
                "--center",
                (section.offsetHeight -
                    section.querySelector(".diagram")!.clientHeight) /
                    2 +
                    "px",
            );
        const observer = new ResizeObserver(align);
        observer.observe(section);
        align();
        return () => observer.disconnect();
    }, [intro]);
    useEffect(() => {
        function change() {
            setReduced(motion.matches);
            if (motion.matches) setIntro(false);
        }
        function navigate() {
            const update = () => {
                setIntro(false);
                setView(route());
                main.current?.focus();
            };
            if (motion.matches || !document.startViewTransition) {
                update();
                return;
            }
            document.startViewTransition(() => flushSync(update));
        }
        motion.addEventListener("change", change);
        window.addEventListener("hashchange", navigate);
        return () => {
            motion.removeEventListener("change", change);
            window.removeEventListener("hashchange", navigate);
        };
    }, []);
    useEffect(() => {
        if (!intro) {
            try {
                sessionStorage.setItem(key, "1");
            } catch {
                /* Storage may be disabled. */
            }
            return;
        }
        const timer = setTimeout(() => setIntro(false), 5000);
        function escape(event: KeyboardEvent) {
            if (event.key === "Escape") setIntro(false);
        }
        window.addEventListener("keydown", escape);
        return () => {
            clearTimeout(timer);
            window.removeEventListener("keydown", escape);
        };
    }, [intro]);
    return (
        <main
            ref={main}
            tabIndex={-1}
            className="grid min-h-dvh place-items-center text-center outline-none"
        >
            {intro && (
                <button
                    className="absolute top-4 right-5 z-10 cursor-pointer p-3 text-sm text-slate-300"
                    onClick={() => setIntro(false)}
                >
                    Skip intro
                </button>
            )}
            <section
                key={view}
                className={intro ? "opening" : view ? "info" : "home"}
            >
                {view ? (
                    <>
                        <h1>
                            {view === "#how" ? "How It Works" : "Meet the Team"}
                        </h1>
                        {view === "#how" ? (
                            <p>
                                Change the pitch, room or background noise in a
                                speech clip. Compare the original and edited
                                recordings to see how the transcript, speaker
                                similarity and vocal delivery change.
                            </p>
                        ) : (
                            <ul>
                                {["Anadhika Goswami", "Joel", "Sandhya"].map(
                                    (name) => (
                                        <li key={name}>{name}</li>
                                    ),
                                )}
                            </ul>
                        )}
                        <a href="#home">← Back</a>
                    </>
                ) : (
                    <>
                        <div className="diagram">
                            <Optics intro={intro} reduced={reduced} />
                        </div>
                        <Wordmark />
                        <div className="copy" inert={intro}>
                            <h2>One voice. Four dimensions.</h2>
                            <p>
                                Explore how words, speaker characteristics,
                                vocal delivery and acoustic environments shape
                                the way machines interpret speech.
                            </p>
                            <nav className="flex flex-wrap justify-center gap-3">
                                <a
                                    href={
                                        import.meta.env.VITE_LAB_URL ||
                                        "/studio"
                                    }
                                >
                                    Enter the Lab{" "}
                                    <span aria-hidden="true">→</span>
                                </a>
                                <a href="#how">How It Works</a>
                                <a href="#team">Meet the Team</a>
                            </nav>
                        </div>
                    </>
                )}
            </section>
        </main>
    );
}
createRoot(document.getElementById("root")!).render(<App />);
