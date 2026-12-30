const glyphs: Record<string, number[]> = {
    M: [17, 27, 31, 21, 17, 17, 17],
    E: [31, 16, 16, 30, 16, 16, 31],
    T: [31, 4, 4, 4, 4, 4, 4],
    H: [17, 17, 17, 31, 17, 17, 17],
    A: [14, 17, 17, 31, 17, 17, 17],
    O: [14, 17, 17, 17, 17, 17, 14],
    W: [17, 17, 17, 21, 21, 31, 10],
    I: [31, 4, 4, 4, 4, 4, 31],
    R: [30, 17, 17, 30, 20, 18, 17],
    K: [17, 18, 20, 24, 20, 18, 17],
    S: [15, 16, 16, 14, 1, 1, 30],
};
export function Title({ text }: { text: string }) {
    return (
        <h1>
            <span className="sr-only">{text}</span>
            <svg
                aria-hidden="true"
                viewBox={"0 0 " + (6 * text.length - 1) + " 7"}
            >
                <path
                    fill="currentColor"
                    d={Array.from(text.toUpperCase(), (c, j) =>
                        glyphs[c]
                            ?.map((r, y) =>
                                Array.from({ length: 5 }, (_, x) =>
                                    r & (16 >> x)
                                        ? "M" +
                                          (j * 6 + x) +
                                          " " +
                                          y +
                                          "h1v1h-1Z"
                                        : "",
                                ).join(""),
                            )
                            .join(""),
                    ).join("")}
                />
            </svg>
        </h1>
    );
}
