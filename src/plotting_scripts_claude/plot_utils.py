"""
plot_utils.py
=============
Central style manager for all thesis plots.

Key design decisions
--------------------
* Consistent named colors per mode across EVERY figure.
  hybrid=blue, map_only=orange, vision_only=green.
* show_title = False  -> no title rendered (LaTeX caption carries the title).
* finalize_plot() saves both PNG (300 dpi) and PDF automatically.
* get_mode_order() enforces a fixed x-axis ordering in every multi-mode plot.
"""

import os
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ---------------------------------------------------------------------------
# GLOBAL STYLE CONFIG
# ---------------------------------------------------------------------------
GLOBAL_PLOTTING_STYLE = {
    "style":      "whitegrid",
    "context":    "paper",
    "font_scale": 1.3,
    "width":      0.45,       # bar / box width
    "show_title": False,      # False = thesis mode; True = debug/notebook
}

# ---------------------------------------------------------------------------
# FIXED MODE PALETTE  - same color for a given mode in every figure
# ---------------------------------------------------------------------------
MODE_COLORS = {
    "hybrid":      "#A8C8E8",   # pastel blue
    "map_only":    "#FFCC99",   # pastel orange
    "vision_only": "#A8DDB5",   # pastel green
}

MODE_ORDER = ["hybrid", "map_only", "vision_only"]


def get_palette(modes=None):
    """Return ordered color list for the given modes (defaults to MODE_ORDER)."""
    if modes is None:
        modes = MODE_ORDER
    return [MODE_COLORS.get(m, "#888888") for m in modes]


def get_mode_order():
    return list(MODE_ORDER)


def apply_global_style():
    """Apply the shared seaborn theme and rcParams."""
    sns.set_theme(
        style=GLOBAL_PLOTTING_STYLE["style"],
        context=GLOBAL_PLOTTING_STYLE["context"],
        font_scale=GLOBAL_PLOTTING_STYLE["font_scale"],
    )
    plt.rcParams.update({
        "figure.figsize":    (10, 6),
        "axes.spines.top":   False,
        "axes.spines.right": False,
    })


def finalize_plot(ax, title, xlabel, ylabel, output_path=None):
    """
    Standardise labels, optionally set title, despine, and save PNG + PDF.

    Parameters
    ----------
    ax          : matplotlib Axes object (or None for current axes)
    title       : string - rendered only when show_title is True
    xlabel      : x-axis label string
    ylabel      : y-axis label string
    output_path : full file path ending in .png.
                  PDF is saved automatically alongside it.
                  Pass None to skip saving (useful for subplot panels).
    """
    if ax is None:
        ax = plt.gca()

    if GLOBAL_PLOTTING_STYLE["show_title"]:
        ax.set_title(title, fontweight="bold", pad=14)

    ax.set_xlabel(xlabel, fontweight="semibold", labelpad=8)
    ax.set_ylabel(ylabel, fontweight="semibold", labelpad=8)

    sns.despine(ax=ax)

    if output_path:
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        pdf_path = os.path.splitext(output_path)[0] + ".pdf"
        plt.savefig(pdf_path, bbox_inches="tight")
        plt.close()


def annotate_bars(ax, fmt="{:.1f}%", offset=7, fontsize=10):
    """Add value labels above every bar patch in the axes."""
    for p in ax.patches:
        h = p.get_height()
        if h > 0:
            ax.annotate(
                fmt.format(h),
                (p.get_x() + p.get_width() / 2.0, h),
                ha="center", va="center",
                xytext=(0, offset), textcoords="offset points",
                fontsize=fontsize, fontweight="bold",
            )


def set_log_y(ax, base=10):
    """Switch y-axis to log scale with clean integer tick labels."""
    ax.set_yscale("log", base=base)
    ax.yaxis.set_major_formatter(ticker.ScalarFormatter())
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
