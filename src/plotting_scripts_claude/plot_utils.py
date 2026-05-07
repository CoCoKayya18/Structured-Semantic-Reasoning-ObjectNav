"""
plot_utils.py - Central style manager
Changes:
- Removed whitegrid background (cleaner look per feedback)
- Pastel mode colors kept
- Added STATE_COLORS with non-mode pastels for internal states
- Added textbox helper for annotations
"""
import os
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.patches import FancyBboxPatch

GLOBAL_PLOTTING_STYLE = {
    "style":      "white",      # CHANGED: no grid background
    "context":    "paper",
    "font_scale": 1.3,
    "width":      0.35,
    "show_title": False,
}

MODE_COLORS = {
    "hybrid":      "#A8C8E8",   # pastel blue
    "map_only":    "#FFCC99",   # pastel orange
    "vision_only": "#A8DDB5",   # pastel green
}

# Internal state colors - deliberately different from mode colors to avoid confusion
STATE_COLORS = {
    "Initialization":      "#C4A4D4",   # pastel purple
    "Map Tracking":        "#F4C2C2",   # pastel pink/rose
    "Vision Tracking":     "#FFE0A0",   # pastel yellow-orange
    "Vision Confirmation": "#B0D4B0",   # pastel sage (different shade from vision_only green)
    "Recovery":            "#B0C8E8",   # pastel steel blue (different from hybrid blue)
    "Vision Exploration":  "#F4B8A0",   # pastel salmon
}

MODE_ORDER = ["hybrid", "map_only", "vision_only"]
VISION_MODES = ["hybrid", "vision_only"]  # modes that use visual perception


def get_palette(modes=None):
    if modes is None:
        modes = MODE_ORDER
    return [MODE_COLORS.get(m, "#AAAAAA") for m in modes]


def get_mode_order():
    return list(MODE_ORDER)


def apply_global_style():
    sns.set_theme(
        style=GLOBAL_PLOTTING_STYLE["style"],
        context=GLOBAL_PLOTTING_STYLE["context"],
        font_scale=GLOBAL_PLOTTING_STYLE["font_scale"],
    )
    plt.rcParams.update({
        "figure.figsize":    (10, 6),
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.grid":         False,   # no grid
    })


def finalize_plot(ax, title, xlabel, ylabel, output_path=None):
    if ax is None:
        ax = plt.gca()
    if GLOBAL_PLOTTING_STYLE["show_title"]:
        ax.set_title(title, fontweight="bold", pad=14)
    ax.set_xlabel(xlabel, fontweight="semibold", labelpad=8)
    ax.set_ylabel(ylabel, fontweight="semibold", labelpad=8)
    ax.grid(False)
    sns.despine(ax=ax)
    if output_path:
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        pdf_path = os.path.splitext(output_path)[0] + ".pdf"
        plt.savefig(pdf_path, bbox_inches="tight")
        plt.close()


def add_textbox(ax, x, y, text, fontsize=9, ha="center", va="center",
                boxstyle="round,pad=0.3", facecolor="white", edgecolor="0.7",
                alpha=0.85, transform=None):
    """
    Add a clean annotation text box to the axes.
    Use ax.transData for data coords, ax.transAxes for relative (0-1) coords.
    """
    if transform is None:
        transform = ax.transData
    ax.text(x, y, text,
            transform=transform,
            fontsize=fontsize, ha=ha, va=va,
            bbox=dict(boxstyle=boxstyle, facecolor=facecolor,
                      edgecolor=edgecolor, alpha=alpha))


def set_log_y(ax, base=10):
    ax.set_yscale("log", base=base)
    ax.yaxis.set_major_formatter(ticker.ScalarFormatter())
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
