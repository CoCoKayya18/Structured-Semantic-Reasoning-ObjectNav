"""
plot_category_success_split.py
=================================
Produces THREE independent figures (one per mode), showing success rate per
target object category.

- Categories sorted by cross-mode mean SR descending (consistent order across all three plots).
- map_only: distinguishes SR=0 with data (hatched bar) vs. no episodes (grey N/A marker).
- Each plot saved as both .png and .pdf.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from plot_utils import apply_global_style, get_palette, get_mode_order

NA_COLOR  = "#E0E0E0"
HATCH_PAT = "////"


def load_category_data(base_dir):
    mode_order = get_mode_order()
    all_data = []

    for root, _, files in os.walk(base_dir):
        if "metrics.csv" not in files:
            continue
        try:
            df = pd.read_csv(os.path.join(root, "metrics.csv"))
            if df.empty:
                continue
            df.columns = [c.strip() for c in df.columns]
            success_col = next((c for c in df.columns if c.lower() == "success"), None)
            goal_col    = next((c for c in df.columns if "goal" in c.lower()
                                and "object" in c.lower()), None)
            if not success_col or not goal_col:
                continue
            parts   = os.path.normpath(root).split(os.sep)
            vln_idx = parts.index("VLNAgent")
            mode    = parts[vln_idx + 1]
            if mode not in mode_order:
                continue
            df["Goal_Object"] = df[goal_col].astype(str).str.lower().str.strip()
            df["Mode"]        = mode
            df["Success"]     = pd.to_numeric(df[success_col], errors="coerce")
            all_data.append(df[["Goal_Object", "Success", "Mode"]])
        except Exception as e:
            print(f"  Warning: {root}: {e}")

    return pd.concat(all_data, ignore_index=True) if all_data else None


def build_summary(master_df, mode_order):
    all_cats = sorted(master_df["Goal_Object"].unique())
    cross = (master_df.groupby("Goal_Object")["Success"]
             .mean().reindex(all_cats, fill_value=0))
    cat_order = cross.sort_values(ascending=False).index.tolist()

    per_mode = {}
    for mode in mode_order:
        sub = master_df[master_df["Mode"] == mode]
        grp = sub.groupby("Goal_Object")["Success"].agg(
            SR="mean", n="count"
        ).reindex(cat_order)
        grp["SR_pct"] = grp["SR"] * 100
        per_mode[mode] = grp

    return per_mode, cat_order


def make_mode_plot(grp_df, cat_order, color, mode, mode_label, output_dir):
    apply_global_style()

    n_cats  = len(cat_order)
    bar_h   = 0.7          # thin horizontal bars
    fig_h   = max(6, n_cats * 0.1)   # compact height scales with category count

    fig, ax = plt.subplots(figsize=(8, fig_h))

    y = np.arange(n_cats)

    for i, cat in enumerate(cat_order):
        if cat not in grp_df.index or pd.isna(grp_df.loc[cat, "n"]) or grp_df.loc[cat, "n"] == 0:
            ax.barh(i, 3, height=bar_h, color=NA_COLOR, edgecolor="white", linewidth=0.3)
            ax.text(3.5, i, "N/A", ha="left", va="center", fontsize=6, color="#999999")
        elif grp_df.loc[cat, "SR_pct"] == 0:
            ax.barh(i, 2, height=bar_h, color=color, hatch=HATCH_PAT,
                    edgecolor="grey", linewidth=0.3)
        else:
            ax.barh(i, grp_df.loc[cat, "SR_pct"], height=bar_h, color=color,
                    edgecolor="white", linewidth=0.3)

    ax.set_yticks(y)
    ax.set_yticklabels(cat_order, fontsize=7)  
    ax.set_xlim(0, 108)
    ax.set_xlabel("Success Rate (%)", fontweight="semibold", fontsize=9)
    ax.set_title(f"Success Rate by Category — {mode_label}", fontweight="bold", fontsize=10)
    sns.despine(ax=ax)

    legend_items = [
        mpatches.Patch(color=color, label="SR > 0%"),
        mpatches.Patch(facecolor=color, hatch=HATCH_PAT, edgecolor="grey", label="Attempted, SR = 0%"),
        mpatches.Patch(facecolor=NA_COLOR, label="No episodes (N/A)"),
    ]
    ax.legend(handles=legend_items, frameon=True, fontsize=7, loc="lower right")

    plt.tight_layout()

    stem = os.path.join(output_dir, f"category_success_{mode}")
    plt.savefig(stem + ".png", dpi=300, bbox_inches="tight")
    plt.savefig(stem + ".pdf", bbox_inches="tight")
    plt.close()
    print(f"  Saved: {stem}.png/.pdf")


def run_category_success_pipeline():
    base_dir   = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/category_analysis"
    os.makedirs(output_dir, exist_ok=True)

    master_df = load_category_data(base_dir)
    if master_df is None:
        print("No data found."); return

    master_df.to_csv(os.path.join(output_dir, "category_success_raw.csv"), index=False)

    mode_order = get_mode_order()
    per_mode, cat_order = build_summary(master_df, mode_order)

    palette = dict(zip(mode_order, get_palette(mode_order)))
    mode_labels = {
        "map_only":    "Map-Only",
        "vision_only": "Vision-Only",
        "hybrid":      "Hybrid",
    }

    for mode in mode_order:
        make_mode_plot(
            grp_df     = per_mode[mode],
            cat_order  = cat_order,
            color      = palette[mode],
            mode       = mode,
            mode_label = mode_labels.get(mode, mode),
            output_dir = output_dir,
        )

    print("All three category plots saved.")


if __name__ == "__main__":
    run_category_success_pipeline()