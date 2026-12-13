"""Draw the HotpotQA boost progress chart as a self-contained SVG.

From this folder: uv run python progress.py .nh/runs progress.svg
(.nh/runs holds the sessions' results; it stays on the machine that ran them.)
"""

# ruff: noqa: E501  (SVG markup reads best on one line)

import json
import pathlib
import sys

runs, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
SESSION = "20261213-131811"
LABELS = {
    0: "Baseline",
    1: "Better search",
    2: "Multi-hop prompt",
    3: "Page links",
    4: "Longer link previews",
    10: "Read the pages the question names",
}
LABEL_LEFT = {3}  # close steps: this label goes left of its dot
GATE_CHANGE = 10  # from this version on, the gate reran borderline gains

W, H = 880, 432
L, R, T, B = 48, 132, 78, 56
Y0, Y1 = 0.65, 0.96


def visible_score(path):
    r = json.loads(path.read_text(encoding="utf-8"))
    hidden = set(r["hidden"])
    scores = [t["score"] for k, t in r["tasks"].items() if k not in hidden]
    return sum(scores) / len(scores)


points = []  # (iteration, score, kept, version)
ses = json.loads((runs / SESSION / "session.json").read_text(encoding="utf-8"))
for v in ses["versions"]:
    kept = v["status"] in ("baseline", "kept")
    score = visible_score(runs / SESSION / f"v{v['n']}" / "results.json")
    points.append((v["n"], score, kept, v["n"]))

n = len(points) - 1


def x(i):
    return L + (W - L - R) * i / n


def y(v):
    return T + (H - T - B) * (Y1 - v) / (Y1 - Y0)


first = points[0][1]
last = [v for _, v, kept, _ in points if kept][-1]  # the best version's score

svg = []
add = svg.append
add(
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
    'font-family="system-ui, -apple-system, \'Segoe UI\', sans-serif" role="img" '
    f'aria-label="Visible score of each version /boost-agent tried in one session: {first:.2f} to {last:.2f} in {n} iterations">'
)
add("""<defs><linearGradient id="wash" x1="0" y1="0" x2="0" y2="1">
<stop offset="0" class="ws" stop-opacity="0.16"/><stop offset="1" class="ws" stop-opacity="0"/></linearGradient></defs>
<style>
.bg{fill:#ffffff}.t1{fill:#191919}.t2{fill:#666666}.grid{stroke:#efefef}.axis{stroke:#c2c2c2}
.s{fill:#257de0}.ws{stop-color:#257de0}.line{stroke:#257de0}.ring{stroke:#ffffff}.miss{stroke:#257de0;fill:#ffffff}
.note{stroke:#c2c2c2}
@media (prefers-color-scheme: dark){.bg{fill:#191919}.t1{fill:#efefef}.t2{fill:#9c9c9c}.grid{stroke:#262626}
.axis{stroke:#474747}.s{fill:#338ced}.ws{stop-color:#338ced}.line{stroke:#338ced}.ring{stroke:#191919}
.miss{stroke:#338ced;fill:#191919}.note{stroke:#474747}}
</style>""")
add(f'<rect class="bg" width="{W}" height="{H}" rx="10"/>')
add(
    f'<text class="t1" x="{L}" y="34" font-size="18" font-weight="600">'
    f"HotpotQA agent: {first:.2f} → {last:.2f}, improved automatically</text>"
)
add(
    f'<text class="t2" x="{L}" y="55" font-size="13">One session: {n} versions tried, '
    "each scored on 200 questions, 2 runs each; threshold 0.005.</text>"
)

# grid and y ticks
for i in range(round((Y1 - Y0) / 0.05) + 1):
    v = Y0 + 0.05 * i
    cls = "axis" if i == 0 else "grid"
    add(
        f'<line class="{cls}" x1="{L}" x2="{W - R + 24}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke-width="1"/>'
    )
    add(
        f'<text class="t2" x="{L - 10}" y="{y(v) + 4:.1f}" font-size="11" text-anchor="end" '
        f'style="font-variant-numeric:tabular-nums">{v:.2f}</text>'
    )
for i, *_ in points:
    if i % 5 == 0:
        add(
            f'<text class="t2" x="{x(i):.1f}" y="{H - B + 18}" font-size="11" text-anchor="middle">{i}</text>'
        )
add(
    f'<text class="t2" x="{x(n / 2):.1f}" y="{H - 8}" font-size="11.5" text-anchor="middle">iteration</text>'
)

# where the gate started rerunning borderline gains, as a quiet note
gx = x(GATE_CHANGE - 0.5)
add(
    f'<line class="note" x1="{gx:.1f}" x2="{gx:.1f}" y1="{y(0.80):.1f}" y2="{H - B}" '
    'stroke-width="1" stroke-dasharray="3 3"/>'
)
add(
    f'<text class="t2" x="{gx + 6:.1f}" y="{y(0.80) + 4:.1f}" font-size="11">'
    "gate reruns borderline gains</text>"
)

# best-so-far step line with a soft wash under it
path = ""
for i, v, kept, _ in points:
    if kept:
        path += f"H{x(i):.1f}V{y(v):.1f}" if path else f"M{x(i):.1f},{y(v):.1f}"
path += f"H{x(n):.1f}"
add(f'<path d="{path}V{H - B}H{x(0):.1f}Z" fill="url(#wash)"/>')
add(
    f'<path class="line" d="{path}" fill="none" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>'
)

# rejected: small hollow rings; kept: filled dots with a surface ring and a label
for i, v, kept, _key in points:
    if not kept:
        add(
            f'<circle class="miss" cx="{x(i):.1f}" cy="{y(v):.1f}" r="2.75" stroke-width="1.25" stroke-opacity="0.55"/>'
        )
for i, v, kept, key in points:
    if kept:
        add(
            f'<circle class="s ring" cx="{x(i):.1f}" cy="{y(v):.1f}" r="4.5" stroke-width="2"/>'
        )
        dx, dy = (14, 4) if i == n else (10, 26)
        anchor = "start"
        if key in LABEL_LEFT:
            dx, dy, anchor = -12, 4, "end"
        add(
            f'<text x="{x(i) + dx:.1f}" y="{y(v) + dy:.1f}" font-size="12" text-anchor="{anchor}">'
            f'<tspan class="t1" font-weight="600">{v:.2f}</tspan>'
            f'<tspan class="t2" dx="5">{LABELS[key]}</tspan></text>'
        )

add("</svg>")
out.write_text("\n".join(svg) + "\n", encoding="utf-8")
