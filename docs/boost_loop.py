"""Draw the /boost-agent loop diagram as a self-contained SVG.

From the repo root: uv run python docs/boost_loop.py docs/boost-loop.svg
"""

# ruff: noqa: E501  (SVG markup reads best on one line)

import sys

W, H = 880, 468
X0, BW, GAP = 60, 165, 32
BH = 84
ROW1 = 76  # band tops
ROW2 = 272
OUT = sys.argv[1]

STEPS = [
    ("Bench", "the agent runs the tasks,", "the judge scores each run"),
    ("Gate", "keeps only real gains,", "otherwise reverts"),
    ("Diagnose", "the coding agent reads", "why tasks failed"),
    ("Change", "prompt, tools or code:", "one commit per version"),
]
JUDGE = [
    ("Dispute", "the coding agent flags it;", "no score changes"),
    ("You settle", "accept, give your score,", "or reject"),
    ("Judge cases", "runs you graded: a test", "set for the judge"),
    ("Judge check", "keeps a new judge prompt", "if it agrees with you more"),
]

STYLE = """<style>
.bg{fill:#ffffff}.t1{fill:#191919}.t2{fill:#666666}.box{fill:#ffffff;stroke:#dcdcdc}
.a{fill:#257de0}.as{stroke:#257de0}.b{fill:#f47230}.bs{stroke:#f47230}.arr{stroke:#a0a0a0}.arrh{fill:#a0a0a0}
.num{fill:#ffffff}.lbl{fill:#ffffff}
@media (prefers-color-scheme: dark){.bg{fill:#191919}.t1{fill:#efefef}.t2{fill:#9c9c9c}
.box{fill:#202020;stroke:#3a3a3a}.a{fill:#338ced}.as{stroke:#338ced}.b{fill:#e76624}.bs{stroke:#e76624}
.arr{stroke:#5c5c5c}.arrh{fill:#5c5c5c}.num{fill:#191919}.lbl{fill:#191919}}
</style>"""


def main():
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}"'
        ' font-family="system-ui, -apple-system, \'Segoe UI\', sans-serif" role="img"'
        ' aria-label="The improvement loop: bench, gate, diagnose, change. The judge loop:'
        ' dispute, you settle, judge cases, judge check, a better judge prompt.">',
        STYLE,
        f'<rect class="bg" width="{W}" height="{H}" rx="10"/>',
        text(
            48,
            34,
            "How /boost-agent improves an agent, and keeps its judge honest",
            "t1",
            18,
            600,
        ),
        text(
            48,
            55,
            "The agent changes during a session. The judge changes only between sessions, and only when you agree.",
            "t2",
            13,
        ),
    ]
    out += band(ROW1, "a", "Improve the agent")
    out += band(ROW2, "b", "Keep the judge in check")

    y1, y2 = ROW1 + 60, ROW2 + 48
    for i, step in enumerate(STEPS):
        out += box(col(i), y1, i + 1, step, "a")
    for i, step in enumerate(JUDGE):
        out += box(col(i), y2, i + 1, step, "b")
    for i in range(3):
        out.append(arrow([(col(i) + BW, y1 + BH / 2), (col(i + 1), y1 + BH / 2)]))
        out.append(arrow([(col(i) + BW, y2 + BH / 2), (col(i + 1), y2 + BH / 2)]))

    # Next version: Change back to Bench, over the top
    ly = ROW1 + 38
    out.append(
        arrow([(mid(3), y1), (mid(3), ly), (mid(0), ly), (mid(0), y1)], "as", "a")
    )
    out += label((mid(0) + mid(3)) / 2, ly, "next version")

    # A wrong judge score: Bench down to Dispute
    out.append(arrow([(mid(0), y1 + BH), (mid(0), y2)], "bs", "b", dash=True))
    out += label(
        mid(0), (ROW1 + 168 + ROW2) / 2 - 6, "a judge score looks wrong", left=True
    )

    # A better judge prompt: Judge check back to Bench, under and up the left side
    by, bx = y2 + BH + 22, 30
    out.append(
        arrow(
            [
                (mid(3), y2 + BH),
                (mid(3), by),
                (bx, by),
                (bx, y1 + BH / 2),
                (col(0), y1 + BH / 2),
            ],
            "bs",
            "b",
        )
    )
    out += label(
        (mid(0) + mid(3)) / 2, by, "a better judge prompt, for the next session"
    )
    out.append("</svg>")
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")


def band(y, cls, title):
    return [
        f'<rect class="{cls}" x="44" y="{y}" width="{W - 88}" height="{168 if y == ROW1 else 172}" rx="10" opacity="0.06"/>',
        f'<circle class="{cls}" cx="{W - 62}" cy="{y + 20}" r="4"/>',
        text(W - 72, y + 24, title, "t1", 13, 600).replace(
            "<text ", '<text text-anchor="end" '
        ),
    ]


def box(x, y, n, step, cls):
    title, line1, line2 = step
    return [
        f'<rect class="box" x="{x}" y="{y}" width="{BW}" height="{BH}" rx="8" stroke-width="1"/>',
        f'<circle class="{cls}" cx="{x + 22}" cy="{y + 24}" r="10"/>',
        f'<text class="num" x="{x + 22}" y="{y + 28}" font-size="11" font-weight="700" text-anchor="middle">{n}</text>',
        text(x + 40, y + 29, title, "t1", 14, 600),
        text(x + 14, y + 54, line1, "t2", 12),
        text(x + 14, y + 70, line2, "t2", 12),
    ]


def arrow(points, line="arr", head="arrh", dash=False):
    d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in points[:-1])
    (ax, ay), (bx, by) = points[-2], points[-1]
    # stop short of the box, then draw the head
    dx, dy = (bx > ax) - (bx < ax), (by > ay) - (by < ay)
    ex, ey = bx - dx * 7, by - dy * 7
    d += f" L{ex:.1f},{ey:.1f}"
    if dx:
        tip = f"{bx - dx:.1f},{by:.1f} {ex:.1f},{by - 4.5:.1f} {ex:.1f},{by + 4.5:.1f}"
    else:
        tip = f"{bx:.1f},{by - dy:.1f} {bx - 4.5:.1f},{ey:.1f} {bx + 4.5:.1f},{ey:.1f}"
    dashed = ' stroke-dasharray="4 4"' if dash else ""
    return (
        f'<path class="{line}" d="{d}" fill="none" stroke-width="1.5" stroke-linejoin="round"{dashed}/>'
        f'<polygon class="{head}" points="{tip}"/>'
    )


def label(x, y, s, left=False):
    if left:
        return [text(x + 10, y + 10, s, "t2", 12)]
    return [
        f'<text class="t2" x="{x:.1f}" y="{y - 6}" font-size="12" text-anchor="middle">{s}</text>'
    ]


def text(x, y, s, cls, size, weight=400):
    return f'<text class="{cls}" x="{x}" y="{y}" font-size="{size}" font-weight="{weight}">{s}</text>'


def col(i):
    return X0 + i * (BW + GAP)


def mid(i):
    return col(i) + BW / 2


main()
