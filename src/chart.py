"""Render an /explain result as a standalone SVG bar chart (no plotting library needed).

The service image only has the runtime dependencies, so the chart is drawn as plain SVG
text. Bars start at zero: blue bars push the prediction above the baseline, orange bars
push it below. Signs are also printed next to every bar, so colour is never the only cue.
"""

from xml.sax.saxutils import escape

UP, DOWN = "#2166ac", "#d6604d"  # colour-blind-safe blue / orange
WIDTH, ROW_H, TOP, LABEL_W, PLOT_W = 840, 26, 74, 300, 380


def _fmt(value: float) -> str:
    return f"{value:,.1f}"


def contributions_svg(result: dict, max_rows: int = 12) -> str:
    """Build the SVG for an explanation dict with ``contributions`` and the two totals.

    ``result`` needs: ``prediction_mwh``, ``baseline_mwh``, ``method`` and ``contributions``
    (a list of dicts with ``feature``, ``value`` and ``contribution_mwh``, largest first).
    """
    rows = list(result["contributions"])[:max_rows]
    amounts = [float(r["contribution_mwh"]) for r in rows]
    lo, hi = min([0.0, *amounts]), max([0.0, *amounts])
    span = (hi - lo) or 1.0
    x_left = LABEL_W + 60  # leave room for value text left of negative bars
    zero_x = x_left + (-lo / span) * PLOT_W
    height = TOP + ROW_H * len(rows) + 46

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
        f'viewBox="0 0 {WIDTH} {height}" font-family="Arial, Helvetica, sans-serif">',
        f'<rect width="{WIDTH}" height="{height}" fill="white"/>',
        '<text x="20" y="28" font-size="18" font-weight="bold" fill="#1b3a5c">'
        f"Why {_fmt(result['prediction_mwh'])} MWh?</text>",
        '<text x="20" y="50" font-size="12" fill="#444">'
        f"Baseline (typical hour) {_fmt(result['baseline_mwh'])} MWh &#8594; each bar shows how "
        "much one feature moved the prediction</text>",
        f'<line x1="{zero_x:.1f}" y1="{TOP - 8}" x2="{zero_x:.1f}" '
        f'y2="{TOP + ROW_H * len(rows)}" stroke="#888" stroke-width="1"/>',
    ]
    for i, (row, amount) in enumerate(zip(rows, amounts, strict=True)):
        y = TOP + i * ROW_H
        bar_w = abs(amount) / span * PLOT_W
        x = zero_x if amount >= 0 else zero_x - bar_w
        colour = UP if amount >= 0 else DOWN
        label = f"{row['feature']} = {float(row['value']):g}"
        text_x = zero_x + bar_w + 6 if amount >= 0 else zero_x - bar_w - 6
        anchor = "start" if amount >= 0 else "end"
        sign = "+" if amount >= 0 else "&#8722;"
        parts += [
            f'<text x="{LABEL_W}" y="{y + 15}" font-size="12" text-anchor="end" fill="#222">'
            f"{escape(label)}</text>",
            f'<rect x="{x:.1f}" y="{y + 3}" width="{max(bar_w, 1):.1f}" height="{ROW_H - 8}" '
            f'fill="{colour}"/>',
            f'<text x="{text_x:.1f}" y="{y + 15}" font-size="12" text-anchor="{anchor}" '
            f'fill="#222">{sign}{_fmt(abs(amount))}</text>',
        ]
    legend_y = TOP + ROW_H * len(rows) + 24
    parts += [
        f'<rect x="20" y="{legend_y - 10}" width="12" height="12" fill="{UP}"/>',
        f'<text x="38" y="{legend_y}" font-size="12" fill="#222">raises demand</text>',
        f'<rect x="140" y="{legend_y - 10}" width="12" height="12" fill="{DOWN}"/>',
        f'<text x="158" y="{legend_y}" font-size="12" fill="#222">lowers demand</text>',
        f'<text x="{WIDTH - 20}" y="{legend_y}" font-size="11" text-anchor="end" fill="#666">'
        f"method: {escape(str(result['method']))}</text>",
        "</svg>",
    ]
    return "\n".join(parts)
