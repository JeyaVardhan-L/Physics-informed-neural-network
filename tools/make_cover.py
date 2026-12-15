"""Draw docs/assets/cover.svg from the recorded headline run (seed 0).

    python -m tools.make_cover
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
W, H, L, R, T, B = 1200, 600, 90, 40, 70, 80
YMIN, YMAX = -1.6, 1.6


def main():
    data = json.loads((ROOT / "results" / "headline.json").read_text(encoding="utf-8"))
    t, truth = data["t"], data["truth"]
    rows = {r["method"]: r for r in data["rows"] if r["seed"] == 0 and "curve" in r}
    dots = rows["pinn"]["dots"]

    def px(x):
        return L + (x / t[-1]) * (W - L - R)

    def py(y):
        return T + (YMAX - max(YMIN, min(YMAX, y))) / (YMAX - YMIN) * (H - T - B)

    def path(xs, ys):
        return "M" + " L".join(f"{px(x):.1f},{py(y):.1f}" for x, y in zip(xs, ys, strict=True))

    ink, muted = "#1c1c1c", "#6b6b6b"
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Georgia, serif">',
        f'<rect width="{W}" height="{H}" fill="#fbfaf7"/>',
        f'<text x="{L}" y="40" font-size="26" fill="{ink}">Two networks, the same ten dots</text>',
        f'<line x1="{L}" y1="{py(0)}" x2="{W - R}" y2="{py(0)}" stroke="#d9d6cf"/>',
        f'<line x1="{px(0.3)}" y1="{T}" x2="{px(0.3)}" y2="{H - B}" stroke="#d9d6cf" stroke-dasharray="4 5"/>',
        f'<text x="{px(0.3) + 8}" y="{T + 18}" font-size="15" fill="{muted}">nothing measured after 0.3 s</text>',
        f'<path d="{path(t, truth)}" fill="none" stroke="{ink}" stroke-width="2.5"/>',
        f'<path d="{path(t, rows["plain"]["curve"])}" fill="none" stroke="#c0392b" stroke-width="3"/>',
        f'<path d="{path(t, rows["pinn"]["curve"])}" fill="none" stroke="#2456a6" stroke-width="3"/>',
    ]
    for a, b in zip(dots["t"], dots["x"], strict=True):
        out.append(f'<circle cx="{px(a):.1f}" cy="{py(b):.1f}" r="6" fill="{ink}"/>')
    for i, (label, colour) in enumerate(
        [("true spring", ink), ("plain network", "#c0392b"), ("physics-informed network (PINN)", "#2456a6")]
    ):
        x = L + i * 330
        out.append(f'<line x1="{x}" y1="{H - 34}" x2="{x + 36}" y2="{H - 34}" stroke="{colour}" stroke-width="4"/>')
        out.append(f'<text x="{x + 46}" y="{H - 28}" font-size="17" fill="{ink}">{label}</text>')
    caption = "time, 0 to 1 s (seed 0 of results/headline.json; curves clipped at the plot edge)"
    out.append(f'<text x="{L}" y="{H - B + 24}" font-size="14" fill="{muted}">{caption}</text>')
    out.append("</svg>")
    (ROOT / "docs" / "assets" / "cover.svg").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
