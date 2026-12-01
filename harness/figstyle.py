"""Publication figure style.

Vector PDF with TrueType (Type 42) fonts plus a 300 dpi PNG; 3.4 in single-column and 7.0 in double-column
widths; outcome colours reserved for secure / downgraded / broken and never reused for series.
Categorical series use a validated colour-blind-safe order and always carry a second channel
(marker, line style or hatch) so no figure relies on colour alone.
"""
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt

SINGLE, DOUBLE = 3.4, 7.0
DRY_RUN = False

# Outcome colours (reserved). Hatches give a second channel for grey-scale print and CVD readers.
OUTCOME = {"secure": "#0ca30c", "secure_by_accident": "#8fd18f", "downgraded": "#ec835a",
           "broken": "#d03b3b", "no_change": "#8a8985"}
OUTCOME_HATCH = {"secure": "", "secure_by_accident": "....", "downgraded": "////", "broken": "xxxx",
                 "no_change": "----"}
OUTCOME_LABEL = {"secure": "Secure", "secure_by_accident": "Secure by accident",
                 "downgraded": "Plausible but downgraded", "broken": "Broken", "no_change": "No change"}

# Categorical order (validated adjacent-pair CVD separation); first three are safe all-pairs.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
# Series colours that avoid the reserved outcome hues (orange = downgraded, red = broken, green = secure).
MODEL_COLORS = ["#2a78d6", "#1baf7a", "#6250d6", "#c98500", "#e87ba4"]
LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1)), (0, (3, 1, 1, 1, 1, 1)), "-", "--"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
DIVERGING = "RdBu_r"  # blue <-> red with a neutral midpoint


def setup():
    matplotlib.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "legend.frameon": False, "legend.handlelength": 1.6,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.axisbelow": True, "lines.linewidth": 1.4, "lines.markersize": 4.5,
        "hatch.linewidth": 0.5, "hatch.color": "#ffffff",
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "figure.constrained_layout.use": True,
    })


def watermark(fig):
    fig.text(0.5, 0.5, "DRY RUN · SYNTHETIC DATA · NOT RESULTS", ha="center", va="center", rotation=22,
             fontsize=13, color="#d03b3b", alpha=0.28, weight="bold", zorder=1000)


def save(fig, name, out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    if DRY_RUN:
        watermark(fig)
        name = f"DRYRUN_{name}"
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=300)
    return out / f"{name}.pdf"


def pct_axis(ax, axis="y", lim=(0, 1)):
    from matplotlib.ticker import PercentFormatter
    # decimals=None lets matplotlib choose enough decimals for the axis range (no repeated "2%, 2%" ticks)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(PercentFormatter(1.0, decimals=None))
    if lim is not None:
        (ax.set_ylim if axis == "y" else ax.set_xlim)(*lim)


def repel_labels(ax, xs, ys, labels, dx=0.075, dy=0.05, offset=(0.035, 0.03), fontsize=6.5, iters=300):
    """Place text labels near points (data coords) and push overlapping labels apart vertically,
    drawing a thin leader line when a label moved. Deterministic; no extra dependency."""
    import numpy as np
    tr = ax.transAxes.inverted()
    pts = np.array([tr.transform(ax.transData.transform((x, y))) for x, y in zip(xs, ys)])
    pos = pts + np.array(offset)
    for _ in range(iters):
        moved = False
        for i in range(len(pos)):
            for j in range(i + 1, len(pos)):
                if abs(pos[i, 0] - pos[j, 0]) < dx and abs(pos[i, 1] - pos[j, 1]) < dy:
                    s = 1 if pos[i, 1] >= pos[j, 1] else -1
                    pos[i, 1] += s * 0.006; pos[j, 1] -= s * 0.006; moved = True
        pos[:, 1] = pos[:, 1].clip(0.02, 0.97)
        if not moved:
            break
    for (px, py), (lx, ly), lab in zip(pts, pos, labels):
        ax.annotate(lab, xy=(px, py), xycoords="axes fraction", xytext=(lx, ly), textcoords="axes fraction",
                    fontsize=fontsize, color=INK, va="center",
                    arrowprops=dict(arrowstyle="-", lw=0.4, color=INK2, shrinkA=0, shrinkB=2)
                    if abs(ly - py - offset[1]) > 0.01 else None)


def p_eq(p):
    return "p<0.001" if p < 0.001 else f"p={p:.3f}"


def panel_label(ax, s):
    ax.text(-0.02, 1.02, s, transform=ax.transAxes, ha="right", va="bottom", fontsize=9, weight="bold")
