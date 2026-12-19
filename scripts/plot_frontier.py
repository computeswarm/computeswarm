"""Generate the README figure from the fast registry and matching curves."""

import json
from html import escape

from scripts.ocm import BASE, ROOT, experiment, validate

LABELS = {
    BASE: "GPT-2 baseline",
    "0001_modern_muon_resformer": "Modern Muon",
    "0002_untied_canon_muon": "Untied Canon",
    "0003_shift_canon_gated_polar_muon": "Gated attention",
    "20261219_codex_rank128": "Rank 128",
}
COLORS = ["#62e3bd", "#fbb577", "#a7a5ff", "#78bffb", "#a7b3bd"]


def chart():
    rows = [
        json.loads(line)
        for line in (ROOT / "leaderboard/registry.jsonl").read_text().splitlines()
    ]
    runs = []
    for row in rows:
        path = experiment(row["experiment_id"])
        d = validate(path, "fast")
        if row["tier"] != "fast" or row["proposal_sha256"] != d["proposal_sha256"][:12]:
            raise ValueError(f"Stale registry entry for {path.name}")
        runs.append((row, d["runs"][0]["history"][1:]))
    best = max(rows, key=lambda r: r["m_flops"])
    target = next(r["val_loss"] for r in rows if r["experiment_id"] == BASE)
    height = max(480, 200 + len(rows) * 53)
    x = lambda f: 80 + 625 * f / max(h[-1]["total_flops"] for _, h in runs)
    top = max(p["val_loss"] for _, h in runs for p in h) + 0.05
    bottom = min(p["val_loss"] for _, h in runs for p in h) - 0.07
    y = lambda loss: 122 + (height - 200) * (top - loss) / (top - bottom)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 {height}" width="1060" height="{height}" role="img">',
        "<title>Fast screen by counted FLOPs to the baseline validation target</title>",
        "<style>text{font-family:Arial,sans-serif;fill:#dce7ed;font-size:16px}.small{fill:#abbac7;font-size:14px}.large{font-weight:bold;font-size:27px}</style>",
        '<rect width="100%" height="100%" rx="14" fill="#101b25"/>',
        '<text x="36" y="46" class="large">How much training compute reaches the same loss?</text>',
        '<text x="36" y="76" class="small">WikiText-103   /   400 steps   /   3.28M tokens   /   one seed   /   Apple M4 Max</text>',
        f'<text x="1020" y="46" class="large" style="fill:#62e3bd" text-anchor="end">{best["m_flops"]:.2f}×</text>',
        '<text x="1020" y="76" class="small" text-anchor="end">Best fast multiplier</text>',
        '<text x="80" y="109" class="small">Validation loss ↓</text>',
        '<text x="758" y="109" class="small">Model</text><text x="1020" y="109" text-anchor="end" class="small">M(FLOPs)</text>',
    ]
    for j in range(5):
        val = bottom + (top - bottom) * j / 4
        yy = y(val)
        svg.append(
            f'<path d="M80 {yy:.1f}H705" stroke="#2b3948"/><text x="65" y="{yy + 5:.1f}" class="small" text-anchor="end">{val:.2f}</text>'
        )
        f = max(h[-1]["total_flops"] for _, h in runs) * j / 4
        svg.append(
            f'<text x="{x(f):.1f}" y="{height - 52}" class="small" text-anchor="middle">{f / 1e12:.0f}</text>'
        )
    svg += [
        f'<text x="390" y="{height - 20}" text-anchor="middle">Counted training FLOPs (trillions)</text>',
        f'<path d="M80 {y(target):.1f}H705" stroke="#d3dfe5" stroke-dasharray="6 6"/>',
        f'<text x="695" y="{y(target) + 23:.1f}" text-anchor="end" class="small">Target {target:.4f}</text>',
    ]
    for i, (r, h) in reversed(list(enumerate(runs))):
        color = COLORS[i % len(COLORS)]
        name = r["experiment_id"]
        label = escape(LABELS.get(name, name[:19]))
        pts = " ".join(f"{x(p['total_flops']):.1f},{y(p['val_loss']):.1f}" for p in h)
        yy = 144 + i * 53
        svg += [
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{3.7 if i == 0 else 2.2}" stroke-linejoin="round"/>',
            f'<circle cx="{x(h[-1]["total_flops"]):.1f}" cy="{y(h[-1]["val_loss"]):.1f}" r="4" fill="{color}"/>',
            f'<circle cx="765" cy="{yy - 5}" r="5" fill="{color}"/><text x="782" y="{yy}">{label}</text>',
            f'<text x="1020" y="{yy}" text-anchor="end" style="fill:{color};font-weight:bold">{r["m_flops"]:.3f}×</text>',
            f'<text x="782" y="{yy + 19}" class="small">Final loss {r["val_loss"]:.4f}</text>',
        ]
    svg += [
        f'<text x="758" y="{height - 49}" class="small">Dashed line = baseline final loss.</text>',
        f'<text x="758" y="{height - 27}" class="small">Crossings use log interpolation.</text>',
        "</svg>",
    ]
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    (ROOT / "leaderboard/frontier.svg").write_text(chart())
