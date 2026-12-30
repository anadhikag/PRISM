import { useState } from "react";
const kinds = ["Correct", "Substitution", "Deletion", "Insertion"];
const examples = [
    [
        "the quick brown fox jumps over the lazy dog",
        "the quick red fox jumps over lazy dogs today",
    ],
    [
        "the quick brown fox jumps over the lazy dog —",
        "the quick red fox jumps over — lazy dog today",
    ],
] as const;
export function Words() {
    const [index, set] = useState(1);
    const [focus, highlight] = useState(-1);
    const [a, b] = examples[index].map((row) => row.split(" "));
    const types = a.map((word, i) =>
        word === b[i] ? 0 : word === "—" ? 3 : b[i] === "—" ? 2 : 1,
    );
    const counts = kinds.map((_, i) => types.filter((x) => x === i).length);
    const n = counts[0] + counts[1] + counts[2];
    return (
        <figure>
            <figcaption>Word alignment · illustrative transcripts</figcaption>
            <label>
                Example{" "}
                <select value={index} onChange={(e) => set(+e.target.value)}>
                    <option value="1">Three error types</option>
                    <option value="0">Four substitutions</option>
                </select>
            </label>
            <p>Reference above, recognition below. A dash marks a gap.</p>
            <div className="tokens">
                {types.map((type, i) => (
                    <span
                        key={i}
                        data-type={type}
                        className={focus === type ? "lit" : ""}
                    >
                        {a[i]}
                        <br />
                        {b[i]}
                        <small>{["✓", "S", "D", "I"][type]}</small>
                    </span>
                ))}
            </div>
            <div className="choices">
                {kinds.map((name, i) => (
                    <button
                        key={name}
                        aria-pressed={focus === i}
                        onClick={() => highlight(focus === i ? -1 : i)}
                    >
                        {name} · {counts[i]}
                    </button>
                ))}
            </div>
            <output>
                ({counts.slice(1).join(" + ")}) / {n} × 100 ={" "}
                {(((types.length - counts[0]) / n) * 100).toFixed(2)}% WER
            </output>
        </figure>
    );
}
function Slider({
    name,
    min,
    max,
    value,
    set,
}: {
    name: string;
    min: number;
    max: number;
    value: number;
    set: (v: number) => void;
}) {
    return (
        <label>
            {name}{" "}
            <input
                type="range"
                min={min}
                max={max}
                value={value}
                onChange={(e) => set(+e.target.value)}
            />
        </label>
    );
}
export function Angle() {
    const [angle, set] = useState(45);
    const r = (angle * Math.PI) / 180;
    return (
        <figure>
            <figcaption>Two dimensions · illustrative unit vectors</figcaption>
            <svg
                viewBox="0 0 440 160"
                role="img"
                aria-label={
                    "Two unit vectors separated by " + angle + " degrees"
                }
            >
                <path
                    d="M90 140a130 130 0 0 1 260 0M220 10V148M50 140H390"
                    stroke="#394863"
                    fill="none"
                />
                <path
                    d={`M260 140 A40 40 0 0 0 ${220 + 40 * Math.cos(r)} ${140 - 40 * Math.sin(r)}`}
                    fill="none"
                    stroke="white"
                />
                {[0, -angle].map((a, i) => (
                    <g
                        key={i}
                        transform={"rotate(" + a + " 220 140)"}
                        fill={i ? "#7fa6ff" : "white"}
                    >
                        <path d="M220 139H339V134L350 140 339 146V141H220Z" />
                    </g>
                ))}
                <text x="360" y="145" fill="white">
                    A
                </text>
                <text
                    x={212 + 143 * Math.cos(r)}
                    y={Math.max(14, 137 - 143 * Math.sin(r))}
                    fill="#7fa6ff"
                >
                    B
                </text>
            </svg>
            <Slider
                name="Angle (degrees)"
                min={0}
                max={180}
                value={angle}
                set={set}
            />
            <output>
                cos({angle}°) = {Math.cos(r).toFixed(3)}
            </output>
        </figure>
    );
}
function trace(fn: (i: number) => number, count = 360) {
    return Array.from(
        { length: count },
        (_, i) =>
            (i ? "L" : "M") +
            (50 + (350 * i) / (count - 1)) +
            " " +
            fn(i).toFixed(2),
    ).join("");
}
export function Pitch() {
    const [shift, set] = useState(2);
    const ratio = 2 ** (shift / 12);
    return (
        <figure>
            <figcaption>
                Illustrative pitch · white source / violet edit
            </figcaption>
            <svg
                viewBox="0 0 420 175"
                role="img"
                aria-label="Two seconds of synthetic voiced pitch with a constant frequency ratio"
            >
                {[100, 150, 200, 250].map((f) => (
                    <g key={f}>
                        <text x="0" y={255 - f * 0.94} fill="#b5c4d9">
                            {f}
                        </text>
                        <path
                            d={"M50 " + (250 - f * 0.94) + "h350"}
                            stroke="#293650"
                        />
                    </g>
                ))}
                {[1, ratio].map((m, i) => (
                    <path
                        key={i}
                        d={trace(
                            (x) =>
                                250 -
                                0.94 *
                                    m *
                                    (165 +
                                        22 * Math.sin(x * 0.029) +
                                        12 * Math.sin(x * 0.053)),
                        )}
                        fill="none"
                        strokeWidth="2"
                        stroke={i ? "currentColor" : "white"}
                    />
                ))}
                <text x="50" y="173" fill="white">
                    Hz · 0 s
                </text>
                <text x="371" y="173" fill="white">
                    2 s
                </text>
            </svg>
            <Slider
                name="Pitch (semitones)"
                min={-3}
                max={3}
                value={shift}
                set={set}
            />
            <output>
                {shift} st · ×{ratio.toFixed(4)} · 165 →{" "}
                {(165 * ratio).toFixed(1)} Hz
            </output>
        </figure>
    );
}
export function Room() {
    const [room, setRoom] = useState(1);
    const [snr, setSnr] = useState(15);
    const decay = [0.35, 0.9, 2.4][room],
        noise = 10 ** (-snr / 20),
        w = 100 + room * 28;
    return (
        <figure>
            <figcaption>Room and noise · schematic, simulated paths</figcaption>
            <div className="choices">
                {["Bedroom", "Hall", "Cathedral"].map((s, i) => (
                    <button
                        key={s}
                        aria-pressed={room === i}
                        onClick={() => setRoom(i)}
                    >
                        {s}
                    </button>
                ))}
            </div>
            <svg
                viewBox="0 0 420 218"
                role="img"
                aria-label="Direct path in white, dashed wall reflections, decay envelope and relative noise"
            >
                <g transform="translate(210,78)" fill="none">
                    <rect
                        x={-w}
                        y={-w * 0.43}
                        width={2 * w}
                        height={w * 0.86}
                        stroke="#627895"
                    />
                    <path
                        d={`M-68 10L0 ${-w * 0.43} 68 10M-68 10L0 ${w * 0.43} 68 10`}
                        stroke="currentColor"
                        strokeDasharray="5 3"
                    />
                    <path d="M-68 10H68" stroke="white" strokeWidth="2" />
                    <circle cx="-68" cy="10" r="5" fill="white" />
                    <circle cx="68" cy="10" r="5" fill="currentColor" />
                </g>
                <path
                    d={trace(
                        (i) =>
                            200 - 45 * 10 ** ((((-3 * i) / 359) * 2.4) / decay),
                    )}
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="2"
                />
                <path
                    d={trace(
                        (i) =>
                            200 -
                            24 * noise * (Math.sin(i * 2) + Math.sin(i * 1.14)),
                    )}
                    stroke="#7fa6ff"
                    fill="none"
                />
                <text x="48" y="216" fill="white">
                    0 s
                </text>
                <text x="350" y="216" fill="white">
                    2.4 s
                </text>
            </svg>
            <p>
                White travels directly. Dashed echoes reach the listener later.
                Amber shows the late decay envelope ({decay} s nominal). Blue
                shows how added noise scales.
            </p>
            <Slider
                name="Target SNR (dB)"
                min={5}
                max={30}
                value={snr}
                set={setSnr}
            />
            <output>
                {snr} dB · noise / signal RMS = {noise.toFixed(4)}
            </output>
        </figure>
    );
}
