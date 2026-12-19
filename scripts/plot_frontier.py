"""
Generates a clean, dark-mode SVG chart of Exact Training FLOPs vs. Validation Loss
from verified experiments/*/result_<tier>.json files -> leaderboard/frontier.svg.
"""

import glob
import json
import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPERIMENTS_DIR = os.path.join(ROOT_DIR, "experiments")
OUT_SVG = os.path.join(ROOT_DIR, "leaderboard", "frontier.svg")

COLORS = [
    "#64748b",  # baseline slate
    "#38bdf8",  # cyan
    "#22c55e",  # emerald
    "#f59e0b",  # amber
    "#a855f7",  # purple
    "#f43f5e",  # rose
]


def main(tier: str = "fast"):
    files = sorted(glob.glob(os.path.join(EXPERIMENTS_DIR, "*", f"result_{tier}.json")))
    reg_path = os.path.join(ROOT_DIR, "leaderboard", "registry.jsonl")
    multipliers = {}
    if os.path.exists(reg_path):
        with open(reg_path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    multipliers[r["experiment_id"]] = r["m_flops"]

    runs = []
    for fpath in files:
        with open(fpath) as f:
            d = json.load(f)
        hist = [pt for pt in d["runs"][0]["history"] if pt["step"] > 0]
        runs.append((d["experiment_id"], hist, d["mean_val_loss"]))

    if not runs:
        print("No verified results to plot.")
        return

    # Sort chronologically so baseline is index 0
    runs.sort(key=lambda x: x[0])

    W, H = 880, 440
    ML, MR, MT, MB = 72, 30, 62, 64
    PW, PH = W - ML - MR, H - MT - MB

    all_flops = [pt["total_flops"] for _, h, _ in runs for pt in h]
    all_loss = [pt["val_loss"] for _, h, _ in runs for pt in h]
    x_min, x_max = 0.0, max(all_flops) * 1.04
    y_min = max(4.0, min(all_loss) - 0.25)
    y_max = min(7.6, max(all_loss) + 0.15)

    def sx(x: float) -> float:
        return ML + (x - x_min) / max(x_max - x_min, 1e-9) * PW

    def sy(y: float) -> float:
        return MT + (y_max - y) / max(y_max - y_min, 1e-9) * PH

    base_loss = next((loss for eid, _, loss in runs if eid == "0000_baseline_gpt2"), runs[0][2])
    best_id, _, best_loss = min(runs, key=lambda r: r[2])
    best_m = multipliers.get(best_id, 1.0)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<defs><style>',
        '  .bg { fill: #0b1120; }',
        '  .grid { stroke: #1e293b; stroke-width: 1; }',
        '  .axis { stroke: #475569; stroke-width: 1.2; }',
        '  .title { fill: #f8fafc; font: 700 18px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }',
        '  .sub { fill: #94a3b8; font: 400 12px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }',
        '  .tick { fill: #94a3b8; font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; }',
        '  .label { fill: #cbd5e1; font: 600 12px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }',
        '  .badge { fill: #052e16; stroke: #22c55e; stroke-width: 1.2; rx: 6; }',
        '  .badge-txt { fill: #4ade80; font: 700 13px ui-monospace, SFMono-Regular, Menlo, monospace; }',
        '</style></defs>',
        f'<rect class="bg" width="{W}" height="{H}" rx="12"/>',
        f'<text class="title" x="{ML}" y="30">Open Compute Multipliers — Exact FLOPs vs. Validation Loss</text>',
        f'<text class="sub" x="{ML}" y="48">WikiText-103 (GPT-2 BPE) · PyTorch FlopCounterMode (fwd + bwd + optimizer.step) · Anti-Reward-Hack Verified</text>',
        f'<rect class="badge" x="{W - 210}" y="16" width="180" height="30" rx="6"/>',
        f'<text class="badge-txt" x="{W - 120}" y="36" text-anchor="middle">BEST: {best_m:.2f}x M(FLOPs)</text>',
    ]

    # Grid lines
    for i in range(6):
        yv = y_min + i * (y_max - y_min) / 5
        yy = sy(yv)
        parts.append(f'<line class="grid" x1="{ML}" y1="{yy:.1f}" x2="{W - MR}" y2="{yy:.1f}"/>')
        parts.append(f'<text class="tick" x="{ML - 10}" y="{yy + 4:.1f}" text-anchor="end">{yv:.2f}</text>')

    for i in range(5):
        xv = x_min + i * (x_max - x_min) / 4
        xx = sx(xv)
        parts.append(f'<line class="grid" x1="{xx:.1f}" y1="{MT}" x2="{xx:.1f}" y2="{H - MB}"/>')
        parts.append(f'<text class="tick" x="{xx:.1f}" y="{H - MB + 18}" text-anchor="middle">{xv/1e14:.1f}e14</text>')

    # Axes
    parts.append(f'<line class="axis" x1="{ML}" y1="{MT}" x2="{ML}" y2="{H - MB}"/>')
    parts.append(f'<line class="axis" x1="{ML}" y1="{H - MB}" x2="{W - MR}" y2="{H - MB}"/>')
    parts.append(f'<text class="label" x="{ML + PW / 2:.1f}" y="{H - 18}" text-anchor="middle">Cumulative Exact Training FLOPs (FlopCounterMode)</text>')
    parts.append(f'<text class="label" x="20" y="{MT + PH / 2:.1f}" text-anchor="middle" transform="rotate(-90 20 {MT + PH / 2:.1f})">Validation Loss (nats / token, lower is better)</text>')

    # Baseline target horizontal line
    by = sy(base_loss)
    parts.append(f'<line x1="{ML}" y1="{by:.1f}" x2="{W - MR}" y2="{by:.1f}" stroke="#64748b" stroke-dasharray="5,5" stroke-width="1.2"/>')
    parts.append(f'<text class="tick" x="{W - MR - 4}" y="{by - 6:.1f}" text-anchor="end">Baseline L* = {base_loss:.4f} (1.00x)</text>')

    # Curves + legend
    lx = ML + 14
    ly = MT + 18
    for idx, (eid, hist, final_loss) in enumerate(runs):
        color = COLORS[idx % len(COLORS)]
        sw = "2.8" if eid == best_id else ("1.8" if idx == 0 else "2.2")
        pts = " ".join(f"{sx(pt['total_flops']):.1f},{sy(pt['val_loss']):.1f}" for pt in hist)
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round" points="{pts}"/>')
        last = hist[-1]
        parts.append(f'<circle cx="{sx(last["total_flops"]):.1f}" cy="{sy(last["val_loss"]):.1f}" r="4" fill="{color}"/>')

        m_val = multipliers.get(eid, 1.0)
        legend_y = ly + idx * 19
        parts.append(f'<rect x="{W - MR - 310}" y="{legend_y - 9}" width="12" height="4" rx="2" fill="{color}"/>')
        parts.append(
            f'<text class="tick" x="{W - MR - 292}" y="{legend_y - 4}">'
            f'{eid} ({m_val:.2f}x · L={final_loss:.3f})</text>'
        )

    parts.append("</svg>")
    os.makedirs(os.path.dirname(OUT_SVG), exist_ok=True)
    with open(OUT_SVG, "w") as f:
        f.write("\n".join(parts) + "\n")
    print(f"Wrote {OUT_SVG}")


if __name__ == "__main__":
    main()
