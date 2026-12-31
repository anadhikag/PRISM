import { useLayoutEffect, useRef } from "react";

const factors = ["CONTENT", "SPEAKER", "STYLE", "BACKGROUND"];
const colors = ["#5fe3d3", "#7fa6ff", "#c6a2ff", "#f3b06a"];
const { sin, exp } = Math;
function sample(i: number, x: number) {
    const burst = (center: number, width: number) =>
        exp(-(((x - center) / width) ** 2));
    const envelope =
        0.08 +
        burst(60, 19) +
        0.52 * burst(103, 12) +
        1.3 * burst(188, 25) +
        0.7 * burst(248, 15) +
        burst(308, 23);
    switch (i) {
        case 0:
            return (
                (2 + 12 * sin(x * 0.042) ** 6) *
                (sin(x * 0.95) + 0.42 * sin(x * 1.9))
            );
        case 1:
            return (7 + 3 * sin(x * 0.06)) * sin(x * 0.44);
        case 2:
            return (8 + 6 * sin(x * 0.053)) * sin(x * 0.61 + 4 * sin(x * 0.08));
        case 3:
            return (
                3 * sin(x * 2.3) +
                4 * sin(x * 1.73) * sin(x * 0.34) +
                2 * sin(x * 3.7)
            );
        default:
            return (
                envelope *
                (24 * sin(0.81 * x + 3 * sin(x * 0.12)) +
                    13 * sin(1.61 * x) +
                    8 * sin(2.32 * x))
            );
    }
}
const clamp = (n: number) => Math.min(1, Math.max(0, n));

export function Optics({
    intro,
    reduced,
}: {
    intro: boolean;
    reduced: boolean;
}) {
    const ref = useRef<SVGSVGElement>(null);
    useLayoutEffect(() => {
        const svg = ref.current!;
        const paths = svg.querySelectorAll<SVGPathElement>(".wave");
        const labels = svg.querySelectorAll("text");
        const rays = svg.querySelectorAll<SVGPathElement>(".ray");
        const start = performance.now();
        let frame = 0,
            last = -100;
        function draw(now: number) {
            if (document.hidden) return;
            if (!reduced) frame = requestAnimationFrame(draw);
            if (now - last < 30) return;
            last = now;
            const time = (now - start) / 1000;
            const t = intro ? time : 5;
            const narrow = innerWidth < 650;
            const tablet = !narrow && innerWidth < 990;
            const end = narrow ? 244 : 515;
            svg.setAttribute(
                "viewBox",
                narrow ? "-260 -162 520 324" : "-550 -142 1100 284",
            );
            const progress = (a: number, b: number) => clamp((t - a) / (b - a));
            svg.style.opacity = String(progress(0, 0.55));
            svg.style.setProperty(
                "--pulse",
                String(progress(1.53, 1.65) * (1 - progress(1.65, 2.32))),
            );
            rays.forEach(
                (p, i) =>
                    (p.style.strokeDashoffset = String(
                        1 - (i ? progress(1.75, 1.93) : progress(1.6, 1.75)),
                    )),
            );
            paths.forEach((p, index) => {
                const i = index - 1;
                const input = i < 0;
                const y0 = input ? 0 : (i - 1.5) * 10;
                // Front triangle slopes from (0,-108) to (+/-120,92).
                const x0 = input ? -end : 0.6 * (108 + y0);
                const length = input
                    ? end - 64.8
                    : end - x0 - (narrow ? 0 : tablet ? 180 : 123);
                const rise = input ? 0 : (i - 1.5) * (narrow ? 69 : 58);
                const fraction = input
                    ? progress(0.6, 1.6)
                    : progress(1.93, 2.54);
                let d = "M" + x0 + " " + y0;
                for (let k = 1; k <= Math.ceil(length * fraction); k++) {
                    const u = Math.min(k / length, fraction);
                    const phase =
                        u * 360 -
                        (reduced
                            ? 0
                            : now * 0.012 +
                              (intro ? Math.min(time, 2.5) * 60 : 150));
                    const amp =
                        sample(i, phase + Math.ceil(-phase / 360) * 360) *
                        Math.sin(Math.PI * u) ** 0.55;
                    const y =
                        y0 +
                        rise * u * (2 - u) +
                        amp *
                            (input ? 1 : Math.min(1, u * 4)) *
                            (narrow ? 0.73 : 1);
                    d +=
                        "L" + (x0 + length * u).toFixed(1) + " " + y.toFixed(1);
                }
                p.setAttribute("d", d);
                if (!input) {
                    const label = labels[i];
                    label.setAttribute(
                        "x",
                        String(narrow ? end : end - (tablet ? 166 : 109)),
                    );
                    label.setAttribute(
                        "y",
                        String(y0 + rise + (narrow ? (i < 2 ? -20 : 34) : 5)),
                    );
                    label.setAttribute("text-anchor", narrow ? "end" : "start");
                    label.style.fontSize = narrow
                        ? "19px"
                        : tablet
                          ? "22px"
                          : "15px";
                    label.style.opacity = String(
                        progress(2.4 + i * 0.09, 2.73 + i * 0.09),
                    );
                }
            });
        }
        const resume = () => {
            cancelAnimationFrame(frame);
            last = -100;
            draw(performance.now());
        };
        resume();
        document.addEventListener("visibilitychange", resume);
        window.addEventListener("resize", resume);
        return () => {
            cancelAnimationFrame(frame);
            document.removeEventListener("visibilitychange", resume);
            window.removeEventListener("resize", resume);
        };
    }, [intro, reduced]);
    return (
        <svg
            ref={ref}
            role="img"
            aria-label="A speech waveform refracts through a prism into content, speaker, style and background."
            opacity="0"
        >
            <defs>
                <linearGradient id="glass" x2="1" y2=".32">
                    <stop stopColor="#71f7ff" stopOpacity=".65" />
                    <stop offset=".18" stopColor="#3984bc" stopOpacity=".24" />
                    <stop offset=".55" stopColor="#141e38" stopOpacity=".42" />
                    <stop offset=".92" stopColor="#9682ff" stopOpacity=".36" />
                    <stop offset="1" stopColor="#faf8ff" stopOpacity=".8" />
                </linearGradient>
                <linearGradient id="rim">
                    <stop stopColor="#71edff" />
                    <stop offset=".46" stopColor="white" />
                    <stop offset="1" stopColor="#b49fff" />
                </linearGradient>
                <radialGradient id="spark">
                    <stop stopColor="white" />
                    <stop offset=".25" stopColor="#befaff" stopOpacity=".55" />
                    <stop offset="1" stopColor="#6fcaff" stopOpacity="0" />
                </radialGradient>
            </defs>
            <g strokeLinejoin="round" fill="url(#glass)">
                <path d="M0 -108L20 -99 130 79 120 92Z" stroke="#adabef" />
                <path d="M-120 92L-96 77 130 79 120 92Z" stroke="#8bbaf8" />
                <path
                    d="M-96 77L20 -99 130 79Z"
                    opacity=".45"
                    stroke="#76cfff"
                />
                <path
                    d="M0 -108L-120 92H120Z"
                    stroke="url(#rim)"
                    strokeWidth="2"
                    style={{ filter: "drop-shadow(0 0 6px #87dcff66)" }}
                />
                <path d="M0 -100L-109 86H110Z" stroke="#dcfaff88" fill="none" />
                <path
                    d="M0 -100L-109 86 -84 69Z M-108 86L82 83 110 86Z M0 -100L109 86 92 72Z"
                    fill="#cffaff40"
                />
                <path
                    d="M-120 92L0 -108 120 92Z"
                    fill="none"
                    stroke="white"
                    strokeWidth="3"
                    style={{ opacity: "var(--pulse)" }}
                />
            </g>
            <path className="wave" stroke="white" />
            <path
                className="ray"
                pathLength="1"
                d="M-64.8 0H0"
                stroke="white"
            />
            {factors.map((name, i) => {
                const y = (i - 1.5) * 10;
                return (
                    <g key={name} color={colors[i]}>
                        <path
                            className="ray"
                            pathLength="1"
                            d={`M0 0L${0.6 * (108 + y)} ${y}`}
                            stroke="currentColor"
                        />
                        <path className="wave" stroke="currentColor" />
                        <text fill="currentColor">{name}</text>
                    </g>
                );
            })}
            <circle
                cx="-64.8"
                r="32"
                fill="url(#spark)"
                style={{ opacity: "var(--pulse)" }}
            />
        </svg>
    );
}
