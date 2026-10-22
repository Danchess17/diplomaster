#!/usr/bin/env python3
"""
График accuracy vs доля обучающей выборки (subset fraction).

Заполните SUBSET_FRACTIONS и RESULTS ниже, затем:
  python plot_subset_accuracy.py              # сохранить и показать
  python plot_subset_accuracy.py --no-show    # только сохранить
  python plot_subset_accuracy.py --out figures/acc_vs_subset.pdf
  python plot_subset_accuracy.py --backend svg   # без matplotlib (только .svg)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, ElementTree

# --- Настройки: редактируйте здесь -------------------------------------------

# Доли train (ось X), в том же порядке, что столбцы в accuracy для каждой модели
SUBSET_FRACTIONS: list[float] = [0.1, 0.3, 0.5, 1.0]

# Название модели -> accuracy на каждой доле (длина = len(SUBSET_FRACTIONS))
RESULTS: dict[str, list[float]] = {
    "full": [30.14, 67.37, 75.96, 86.52],
    "colora": [27.99, 49.95, 52.29, 77.00],
    "oft-64": [38.54, 69.21, 77.38, 86.63],
    "oft-128": [43.52, 74.00, 79.72, 87.11],
    "oft-256": [45.70, 73.66, 82.33, 87.43],
    "oft-512": [46.35, 76.65, 82.49, 88.00],

}

# Accuracy в процентах (0–100)
Y_MIN = 0.0
Y_MAX = 100.0

X_LABEL = "Train subset fraction"
Y_LABEL = "Accuracy (%)"
TITLE = "Accuracy vs training subset size"

COLORS: list[str] = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
]

# -----------------------------------------------------------------------------


def _open_file(path: Path) -> None:
    import shutil
    import subprocess
    import webbrowser

    path = path.resolve()
    opener = shutil.which("xdg-open")
    if opener:
        subprocess.run([opener, str(path)], check=False)
        return
    webbrowser.open(path.as_uri())


def _validate(fractions: list[float], results: dict[str, list[float]]) -> None:
    n = len(fractions)
    if n == 0:
        raise ValueError("SUBSET_FRACTIONS is empty")
    for name, accs in results.items():
        if len(accs) != n:
            raise ValueError(
                f"Model '{name}': expected {n} accuracy values for fractions {fractions}, "
                f"got {len(accs)}"
            )


def _write_svg(
    path: Path,
    fractions: list[float],
    results: dict[str, list[float]],
    *,
    width: int = 800,
    height: int = 500,
    x_label: str = X_LABEL,
    y_label: str = Y_LABEL,
    title: str | None = TITLE,
    colors: list[str] | None = None,
    y_min: float = Y_MIN,
    y_max: float = Y_MAX,
) -> None:
    """Line chart as SVG (stdlib only, no matplotlib)."""
    colors = colors or COLORS
    margin_l, margin_r, margin_t, margin_b = 72, 24, 48 if title else 24, 64
    plot_w = width - margin_l - margin_r
    plot_h = height - margin_t - margin_b

    x_min, x_max = min(fractions), max(fractions)
    if x_max == x_min:
        x_max = x_min + 1.0

    def x_px(x: float) -> float:
        return margin_l + (x - x_min) / (x_max - x_min) * plot_w

    def y_px(y: float) -> float:
        y = max(y_min, min(y_max, y))
        return margin_t + (1.0 - (y - y_min) / (y_max - y_min)) * plot_h

    svg = Element(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "width": str(width),
            "height": str(height),
            "viewBox": f"0 0 {width} {height}",
        },
    )

    # grid + y ticks
    for t in range(6):
        yv = y_min + (y_max - y_min) * t / 5
        yy = y_px(yv)
        SubElement(
            svg,
            "line",
            {
                "x1": str(margin_l),
                "y1": f"{yy:.2f}",
                "x2": str(width - margin_r),
                "y2": f"{yy:.2f}",
                "stroke": "#ddd",
                "stroke-width": "1",
            },
        )
        txt = SubElement(svg, "text", {"x": str(margin_l - 8), "y": f"{yy + 4:.2f}", "text-anchor": "end"})
        txt.text = f"{yv:.0f}"

    # x ticks
    for xf in fractions:
        xx = x_px(xf)
        SubElement(
            svg,
            "line",
            {
                "x1": f"{xx:.2f}",
                "y1": str(margin_t),
                "x2": f"{xx:.2f}",
                "y2": str(height - margin_b),
                "stroke": "#ddd",
                "stroke-width": "1",
            },
        )
        txt = SubElement(
            svg,
            "text",
            {"x": f"{xx:.2f}", "y": str(height - margin_b + 20), "text-anchor": "middle"},
        )
        txt.text = str(xf)

    # axes box
    SubElement(
        svg,
        "rect",
        {
            "x": str(margin_l),
            "y": str(margin_t),
            "width": str(plot_w),
            "height": str(plot_h),
            "fill": "none",
            "stroke": "#333",
            "stroke-width": "1",
        },
    )

    # lines + markers
    legend_y = margin_t + 8
    for i, (name, accs) in enumerate(results.items()):
        color = colors[i % len(colors)]
        pts = " ".join(f"{x_px(f):.2f},{y_px(a):.2f}" for f, a in zip(fractions, accs))
        SubElement(
            svg,
            "polyline",
            {"points": pts, "fill": "none", "stroke": color, "stroke-width": "2.5"},
        )
        for f, a in zip(fractions, accs):
            SubElement(
                svg,
                "circle",
                {
                    "cx": f"{x_px(f):.2f}",
                    "cy": f"{y_px(a):.2f}",
                    "r": "5",
                    "fill": color,
                },
            )
        # legend swatch
        lx = width - margin_r - 140
        ly = legend_y + i * 22
        SubElement(
            svg,
            "line",
            {"x1": str(lx), "y1": str(ly), "x2": str(lx + 24), "y2": str(ly), "stroke": color, "stroke-width": "3"},
        )
        lt = SubElement(svg, "text", {"x": str(lx + 30), "y": str(ly + 4), "font-size": "13"})
        lt.text = name

    if title:
        tt = SubElement(
            svg,
            "text",
            {"x": str(width / 2), "y": "28", "text-anchor": "middle", "font-size": "16", "font-weight": "bold"},
        )
        tt.text = title

    xl = SubElement(
        svg,
        "text",
        {"x": str(margin_l + plot_w / 2), "y": str(height - 12), "text-anchor": "middle", "font-size": "14"},
    )
    xl.text = x_label

    yl = SubElement(
        svg,
        "text",
        {
            "x": "18",
            "y": str(margin_t + plot_h / 2),
            "text-anchor": "middle",
            "font-size": "14",
            "transform": f"rotate(-90 18 {margin_t + plot_h / 2})",
        },
    )
    yl.text = y_label

    path.parent.mkdir(parents=True, exist_ok=True)
    ElementTree(svg).write(path, encoding="utf-8", xml_declaration=True)


def plot_accuracy_vs_subset_matplotlib(
    fractions: list[float],
    results: dict[str, list[float]],
    *,
    x_label: str = X_LABEL,
    y_label: str = Y_LABEL,
    title: str | None = TITLE,
    colors: list[str] | None = None,
    ylim: tuple[float, float] | None = (Y_MIN, Y_MAX),
    figsize: tuple[float, float] = (7.0, 4.5),
) -> object:
    import matplotlib.pyplot as plt

    colors = colors or COLORS
    fig, ax = plt.subplots(figsize=figsize)
    for i, (name, accs) in enumerate(results.items()):
        color = colors[i % len(colors)]
        ax.plot(fractions, accs, label=name, color=color, marker="o", linewidth=2.0, markersize=7.0)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    if title:
        ax.set_title(title)
    ax.set_xticks(fractions)
    ax.set_xticklabels([str(f) for f in fractions])
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best", framealpha=0.9)
    fig.tight_layout()
    return fig


def main() -> None:
    p = argparse.ArgumentParser(description="Plot accuracy vs train subset fraction")
    p.add_argument("--out", type=str, default="subset_accuracy.png", help="Output file path")
    p.add_argument(
        "--backend",
        type=str,
        choices=("auto", "matplotlib", "svg"),
        default="auto",
        help="auto: svg for .svg, else try matplotlib",
    )
    p.add_argument("--no-title", action="store_true")
    p.add_argument(
        "--no-show",
        action="store_true",
        help="Do not display the figure after saving",
    )
    args = p.parse_args()
    show = not args.no_show

    _validate(SUBSET_FRACTIONS, RESULTS)
    title = None if args.no_title else TITLE
    out = Path(args.out)
    use_svg = args.backend == "svg" or (args.backend == "auto" and out.suffix.lower() == ".svg")

    if use_svg:
        if out.suffix.lower() != ".svg":
            out = out.with_suffix(".svg")
        _write_svg(
            out,
            SUBSET_FRACTIONS,
            RESULTS,
            title=title,
            y_min=Y_MIN,
            y_max=Y_MAX,
        )
        print(f"saved: {out.resolve()}", flush=True)
        if show:
            _open_file(out)
        return

    try:
        import matplotlib.pyplot as plt

        fig = plot_accuracy_vs_subset_matplotlib(SUBSET_FRACTIONS, RESULTS, title=title)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"saved: {out.resolve()}", flush=True)
        if show:
            plt.show()
        else:
            plt.close(fig)
    except ImportError as e:
        fallback = out.with_suffix(".svg")
        print(f"matplotlib unavailable ({e}); writing SVG to {fallback}", flush=True)
        _write_svg(
            fallback,
            SUBSET_FRACTIONS,
            RESULTS,
            title=title,
            y_min=Y_MIN,
            y_max=Y_MAX,
        )
        print(f"saved: {fallback.resolve()}", flush=True)
        if show:
            _open_file(fallback)


if __name__ == "__main__":
    main()
