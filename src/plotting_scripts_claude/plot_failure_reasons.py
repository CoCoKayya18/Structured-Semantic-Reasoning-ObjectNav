"""
plot_failure_reasons.py
=======================
Classifies every failed episode using the EXACT decision_reason strings
emitted by agent.py — no guesswork, no keyword soup.

Taxonomy (sourced directly from every `return action, decision_reason` in agent.py)
------------------------------------------------------------------------------------

TERMINAL returns (agent explicitly stops the episode):
  1. "Recovery failed (Timeout)"
       → RECOVERY state, recovery_steps > 20. Agent physically wedged.
         Code path: RECOVERY block, hard limit check.

  2. "Navigation Stagnation"
       → VISION_EXPLORATION, sampling_failure_count > 10.
         Code path: exploration sampling block, no valid frontiers found.

  3. "Goal not in semantic map and vision disabled. Terminating instantly."
       → MAP_TRACKING only mode, target not present in offline map.
         Code path: map-only guard at top of get_action().

  4. "Map target lost. No vision."
       → MAP_TRACKING, map lost AND vision disabled. Only possible in map_only mode.
         Code path: map context not FOUND + cfg.use_vision == False.

NON-TERMINAL that become failures when step budget (500) expires:
  5. "Goal Confirmation Sequence"   |
     "Confirmation: Aligning to Target"  → Agent reached goal area but looped in
                                            confirmation without succeeding (vision
                                            confirmation false-negative or bad angle).

  6. "Default exploration"           → catch-all init value. Agent was still
     (any other non-Goal-Confirmed     exploring / wandering when step budget hit.
      reason at step 500)

SUCCESS (excluded from failure plots):
  "Goal Confirmed"  → VISION_CONFIRMATION succeeded (goal_visible_hits > 1).

ADDITIONALLY, for failed episodes where decision_reason == "Goal Confirmed"
(i.e. the episode ended with STOP but Success == 0):
  7. "Goal Confirmed" + Success == 0
       → False Positive: agent's vision confirmation fired, it stopped, but
         the geodesic distance to the nearest valid goal was > 1 m.
         This means the vision model confirmed the wrong object instance.

Columns used
------------
  Last decision reason  : decision_reason string logged at episode end
  Steps                 : total steps taken (500 = step-budget timeout)
  Success               : 1.0 = success, 0.0 = failure
  Dist_to_Goal          : geodesic distance at termination (for context/violin)
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from plot_utils import (
    apply_global_style,
    finalize_plot,
    get_mode_order,
    get_palette,
    GLOBAL_PLOTTING_STYLE,
    set_log_y,
    MODE_COLORS,
)

# ──────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ──────────────────────────────────────────────────────────────────────────────
MAX_STEPS = 500   # OVON hard step ceiling

# Human-readable display labels — kept short for axis readability
FAILURE_LABELS = {
    "Recovery Failure":          "Recovery\nFailure",
    "Navigation Stagnation":     "Navigation\nStagnation",
    "Map Target Not Found":      "Map Target\nNot Found",
    "Confirmation Error (Timeout)": "Confirmation\nLoop (Timeout)",
    "Exploration Timeout":       "Exploration\nTimeout",
    "False Positive":            "False\nPositive",
}

# Display order for the stacked overview chart
ALL_CATS_ORDER = [
    "False Positive",
    "Confirmation Error (Timeout)",
    "Exploration Timeout",
    "Navigation Stagnation",
    "Recovery Failure",
    "Map Target Not Found",
]

# Pastel palette — distinct from MODE_COLORS
FAILURE_COLORS = {
    "False Positive":            "#A8C8E8",   # pastel blue
    "Confirmation Error (Timeout)": "#FFE0A0",   # pastel yellow
    "Exploration Timeout":       "#F4B8A0",   # pastel salmon
    "Navigation Stagnation":     "#A8DDB5",   # pastel green
    "Recovery Failure":          "#F4C2C2",   # pastel rose
    "Map Target Not Found":      "#C4A4D4",   # pastel purple
}

MODE_LABELS = {
    "hybrid":      "Hybrid",
    "map_only":    "Map-Only",
    "vision_only": "Vision-Only",
}

# ──────────────────────────────────────────────────────────────────────────────
# EXACT-MATCH CLASSIFICATION
# Maps every decision_reason string from agent.py to a failure category.
# ──────────────────────────────────────────────────────────────────────────────

# Strings that mean the confirmation loop was running when the budget expired
_CONFIRMATION_REASONS = {
    "goal confirmation sequence",
    "confirmation: aligning to target",
}

# Hard-terminal strings that write "stop" while Steps < 500
# Key: lowercase substring to match; Value: failure category
_TERMINAL_MAP = {
    "recovery failed (timeout)":
        "Recovery Failure",
    "navigation stagnation":
        "Navigation Stagnation",
    "goal not in semantic map and vision disabled":
        "Map Target Not Found",
    "map target lost. no vision":
        "Map Target Not Found",
}


def classify_failure(row) -> str:
    """
    Classify one failed episode row into exactly one failure category.

    Priority order (first match wins):
      1. False Positive              — "Goal Confirmed" emitted but Success=0
      2. Recovery Failure            — hard-terminal from RECOVERY block
      3. Navigation Stagnation       — hard-terminal from exploration sampling
      4. Map Target Not Found        — hard-terminal from map-only guard
      5. Confirmation Loop Timeout   — inside VISION_CONFIRMATION at step 500
      6. Exploration Timeout         — everything else (still exploring at 500)
    """
    reason = str(row.get("Last decision reason", "")).strip().lower()

    # ── 1. False Positive ────────────────────────────────────────────────────
    # Agent issued STOP ("Goal Confirmed") but geodesic distance > 1 m.
    # The confirmation procedure accepted the wrong object instance.
    if "goal confirmed" in reason:
        return "False Positive"

    # ── 2-4. Hard-terminal stops (explicit stop, Steps << 500) ───────────────
    for key, category in _TERMINAL_MAP.items():
        if key in reason:
            return category

    # ── 5. Confirmation loop hit step budget ─────────────────────────────────
    # Agent entered VISION_CONFIRMATION but couldn't confirm in time.
    # The last logged reason is from inside the confirmation sequence.
    if any(r in reason for r in _CONFIRMATION_REASONS):
        return "Confirmation Error (Timeout)"

    # ── 6. Exploration / catch-all timeout ───────────────────────────────────
    # Agent was still navigating or exploring when the 500-step wall was hit.
    return "Exploration Timeout"


# ──────────────────────────────────────────────────────────────────────────────
# DATA LOADING  (mirrors plot_category_success_split.py / plot_episode_spl_scatter.py)
# ──────────────────────────────────────────────────────────────────────────────
def load_failure_data(base_dir: str) -> pd.DataFrame:
    """
    Walk base_dir, find every metrics.csv, classify failed episodes.

    Returns DataFrame with columns:
        Experiment_Mode | Failure_Category | Steps | Dist_to_Goal | Soft_SPL
    """
    mode_order = get_mode_order()
    records    = []

    for root, _, files in os.walk(base_dir):
        if "metrics.csv" not in files:
            continue
        try:
            df = pd.read_csv(os.path.join(root, "metrics.csv"))
            if df.empty:
                continue
            df.columns = [c.strip() for c in df.columns]

            # ── infer mode from directory path (same as other scripts) ───────
            parts = os.path.normpath(root).split(os.sep)
            if "VLNAgent" not in parts:
                continue
            vln_idx = parts.index("VLNAgent")
            mode    = parts[vln_idx + 1]
            if mode not in mode_order:
                continue

            # ── locate columns (case-insensitive, flexible naming) ────────────
            col_lower = {c.lower().replace(" ", "_"): c for c in df.columns}

            def find_col(*candidates):
                for c in candidates:
                    if c in col_lower:
                        return col_lower[c]
                return None

            success_col = find_col("success")
            step_col    = find_col("steps", "total_steps")
            reason_col  = find_col("last_decision_reason", "last decision reason",
                                   "decision_reason", "reason", "failure_reason")
            dtg_col     = find_col("dist_to_goal")
            sspl_col    = find_col("soft_spl", "soft-spl")

            if not success_col:
                print(f"  Skipping {root}: no 'Success' column found")
                continue

            for _, row in df.iterrows():
                try:
                    success = float(row[success_col])
                except (ValueError, TypeError):
                    continue
                if success == 1.0:
                    continue   # skip successes

                row_dict = {
                    "Steps":                int(float(row[step_col]))   if step_col   else 0,
                    "Last decision reason": str(row[reason_col])        if reason_col else "",
                    "Dist_to_Goal":         float(row[dtg_col])         if dtg_col    else np.nan,
                    "Soft_SPL":             float(row[sspl_col])        if sspl_col   else np.nan,
                }
                records.append({
                    "Experiment_Mode":  mode,
                    "Failure_Category": classify_failure(row_dict),
                    "Steps":            row_dict["Steps"],
                    "Dist_to_Goal":     row_dict["Dist_to_Goal"],
                    "Soft_SPL":         row_dict["Soft_SPL"],
                })

        except Exception as e:
            print(f"  Warning [{root}]: {e}")

    return pd.DataFrame(records)


# ──────────────────────────────────────────────────────────────────────────────
# PLOTTING
# ──────────────────────────────────────────────────────────────────────────────
def plot_terminal_bar(reason_counts, mode_order, output_dir):
    """
    Panel A — Hard-terminal failures only:
      Recovery Failure | Navigation Stagnation | Map Target Not Found
    These are episodes the agent explicitly stopped BEFORE hitting the step budget.
    Grouped bar, one cluster per category.
    """
    hard_cats = ["Recovery Failure", "Navigation Stagnation", "Map Target Not Found"]
    sub = reason_counts[reason_counts["Failure_Category"].isin(hard_cats)]

    if sub.empty or sub["Count"].sum() == 0:
        print("  No hard-terminal failures found — skipping terminal panel.")
        return

    apply_global_style()
    fig, ax = plt.subplots(figsize=(max(10, len(mode_order) * 3.0), 5))

    n_cats    = len(hard_cats)
    n_modes   = len(mode_order)
    group_w   = GLOBAL_PLOTTING_STYLE["width"]   # total width reserved per category
    bar_w     = group_w / n_modes                # width of each individual bar
    x         = np.arange(n_cats)
    offsets   = np.linspace(-(group_w - bar_w) / 2,
                             (group_w - bar_w) / 2,
                             n_modes)

    for mode, offset in zip(mode_order, offsets):
        mode_sub = sub[sub["Experiment_Mode"] == mode].set_index("Failure_Category")
        vals = [float(mode_sub.loc[cat, "Count"]) if cat in mode_sub.index else 0.0
                for cat in hard_cats]
        bars = ax.bar(
            x + offset, vals, width=bar_w,
            label=MODE_LABELS.get(mode, mode),
            color=MODE_COLORS[mode], edgecolor="white", linewidth=0.6,
        )
        for bar, val in zip(bars, vals):
            if val >= 1:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + max(vals) * 0.02,
                    str(int(val)),
                    ha="center", va="bottom", fontsize=8, fontweight="bold",
                )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [FAILURE_LABELS.get(c, c) for c in hard_cats], rotation=0, ha="center",
    )
    ax.legend(title="Mode", frameon=True, fontsize=9,
              loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0)

    finalize_plot(
        ax,
        title="Hard-Terminal Failure Modes by Navigation Mode",
        xlabel="Failure Category",
        ylabel="Number of Episodes",
        output_path=os.path.join(output_dir, "failure_reason_terminal.png"),
    )
    print(f"  Saved: {output_dir}/failure_reason_terminal.png/.pdf")


def plot_budget_bar(reason_counts, mode_order, output_dir):
    """
    Panel B — Step-budget failures (hit 500-step wall):
      False Positive | Confirmation Loop Timeout | Exploration Timeout
    Grouped bar, log-y scale.
    """
    budget_cats = ["False Positive", "Confirmation Error (Timeout)", "Exploration Timeout"]
    sub = reason_counts[reason_counts["Failure_Category"].isin(budget_cats)]

    if sub.empty or sub["Count"].sum() == 0:
        print("  No step-budget failures found — skipping budget panel.")
        return

    apply_global_style()
    fig, ax = plt.subplots(figsize=(max(11, len(mode_order) * 3.5), 5))

    n_cats    = len(budget_cats)
    n_modes   = len(mode_order)
    group_w   = GLOBAL_PLOTTING_STYLE["width"]   # total width reserved per category
    bar_w     = group_w / n_modes                # width of each individual bar
    x         = np.arange(n_cats)
    # centre the group, then space bars within it by exactly bar_w
    offsets   = np.linspace(-(group_w - bar_w) / 2,
                             (group_w - bar_w) / 2,
                             n_modes)

    for mode, offset in zip(mode_order, offsets):
        mode_sub = sub[sub["Experiment_Mode"] == mode].set_index("Failure_Category")
        vals = [float(mode_sub.loc[cat, "Count"]) if cat in mode_sub.index else 0.0
                for cat in budget_cats]
        bars = ax.bar(
            x + offset, vals, width=bar_w,
            label=MODE_LABELS.get(mode, mode),
            color=MODE_COLORS[mode], edgecolor="white", linewidth=0.6,
        )
        for bar, val in zip(bars, vals):
            if val >= 1:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val * 1.12,
                    str(int(val)),
                    ha="center", va="bottom", fontsize=8, fontweight="bold",
                )

    set_log_y(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [FAILURE_LABELS.get(c, c) for c in budget_cats], rotation=0, ha="center",
    )
    ax.legend(title="Mode", frameon=True, fontsize=9,
              loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0)

    finalize_plot(
        ax,
        title="Step-Budget Failure Modes by Navigation Mode",
        xlabel="Failure Category",
        ylabel="Number of Episodes (log scale)",
        output_path=os.path.join(output_dir, "failure_reason_bar.png"),
    )
    print(f"  Saved: {output_dir}/failure_reason_bar.png/.pdf")


def plot_stacked_overview(master_df, mode_order, output_dir):
    """
    Single axes with a stacked bar per mode.
    For each bar, a small inset axes is placed directly to its right showing
    ONLY the minor failure categories (Confirmation Error, Exploration Timeout,
    Navigation Stagnation, Recovery Failure) for that mode, starting from zero.
    A bracket + arrow on the main bar points into the inset.
    """
    SMALL_CATS = [
        "Confirmation Error (Timeout)",
        "Exploration Timeout",
        "Navigation Stagnation",
        "Recovery Failure",
    ]
    BASE_CATS = {"False Positive", "Map Target Not Found"}

    pivot = (
        master_df
        .groupby(["Experiment_Mode", "Failure_Category"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=ALL_CATS_ORDER, fill_value=0)
        .reindex(mode_order, fill_value=0)
    )

    apply_global_style()

    # Single main axes — wider to leave room for the per-bar insets on the right
    fig, ax = plt.subplots(figsize=(max(14, len(mode_order) * 4 + 4), 6))

    x_labels = [MODE_LABELS.get(m, m) for m in pivot.index]
    x        = np.arange(len(x_labels))
    bar_w    = GLOBAL_PLOTTING_STYLE["width"]
    INLINE_THRESHOLD = pivot[ALL_CATS_ORDER].sum(axis=1).max() * 0.02

    # ── Main stacked bar ─────────────────────────────────────────────────────
    bottom       = np.zeros(len(x))
    segment_info = {i: [] for i in range(len(x))}   # xi → [(bot, val, cat)]

    for cat in ALL_CATS_ORDER:
        if cat not in pivot.columns:
            continue
        vals  = pivot[cat].values.astype(float)
        color = FAILURE_COLORS[cat]
        ax.bar(
            x, vals, bottom=bottom,
            label=FAILURE_LABELS.get(cat, cat).replace("\n", " "),
            color=color, width=bar_w, edgecolor="white", linewidth=0.5,
        )
        for xi, val, bot in zip(x, vals, bottom):
            segment_info[xi].append((bot, val, cat))
            if val >= INLINE_THRESHOLD:
                ax.text(
                    xi, bot + val / 2, str(int(val)),
                    ha="center", va="center",
                    fontsize=9, fontweight="bold", color="white",
                )
        bottom += vals

    y_top = bottom.max()
    ax.set_ylim(0, y_top * 1.08)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=10)
    ax.set_ylabel("Failed Episodes", fontweight="semibold", labelpad=8)
    ax.set_xlabel("Navigation Mode", fontweight="bold", labelpad=8)
    sns.despine(ax=ax)

    # Legend below
    handles, labels_leg = ax.get_legend_handles_labels()
    fig.legend(
        handles, labels_leg,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.04),
        ncol=len(handles),
        fontsize=8, frameon=True,
        title="Failure Category", title_fontsize=8,
    )

    # ── Per-bar inset axes ───────────────────────────────────────────────────
    # We need the figure's display transform to place insets in figure coords.
    # Insets are placed to the right of each bar using ax.transData → fig coords.
    fig.canvas.draw()   # needed to finalise transforms before reading them

    # Shared y-scale based only on TOP_CATS across inset modes
    TOP_CATS_SCALE = ["Navigation Stagnation", "Recovery Failure"]
    max_small = max(
        sum(float(pivot.loc[mode, cat]) for cat in TOP_CATS_SCALE if cat in pivot.columns)
        for mode in mode_order
    )
    max_small = max(max_small, 5)   # floor so the inset is never degenerate

    inset_w  = 0.09    # inset width  in figure fraction
    inset_h  = 0.35    # inset height in figure fraction
    inset_gap = 0.01   # gap between bar right edge and inset left edge

    # Only show insets for modes that have tiny top segments worth zooming
    INSET_MODES = {"hybrid", "vision_only"}
    # The truly tiny top-of-bar categories (Navigation Stagnation, Recovery Failure)
    TOP_CATS = ["Navigation Stagnation", "Recovery Failure"]

    for xi, mode in enumerate(mode_order):
        # Skip modes that don't need a zoom
        if mode not in INSET_MODES:
            continue

        # Only the tiny top cats for this inset
        small_vals = [float(pivot.loc[mode, cat]) if cat in pivot.columns else 0.0
                      for cat in TOP_CATS]
        small_total = sum(small_vals)

        if small_total == 0:
            continue

        # Bracket covers only the TOP_CATS region at the very tip of the bar
        bar_top  = sum(v for (_, v, _) in segment_info[xi])
        base_top = bar_top - small_total   # bottom of the top-cats region

        # Convert data coords of bar right edge to figure fraction
        bar_right_data = xi + bar_w / 2
        # Use ax transform: data → display → figure
        disp_pt = ax.transData.transform((bar_right_data, (base_top + bar_top) / 2))
        fig_pt  = fig.transFigure.inverted().transform(disp_pt)

        # Inset position: to the right of the bar, vertically centred on the bar
        disp_bot = ax.transData.transform((bar_right_data, base_top))
        disp_top = ax.transData.transform((bar_right_data, bar_top))
        fig_bot  = fig.transFigure.inverted().transform(disp_bot)[1]
        fig_top_ = fig.transFigure.inverted().transform(disp_top)[1]
        inset_bottom = (fig_bot + fig_top_) / 2 - inset_h / 2
        inset_left   = fig_pt[0] + inset_gap

        ax_in = fig.add_axes([inset_left, inset_bottom, inset_w, inset_h])

        # Draw only the top cats as a mini stacked bar (single bar at x=0)
        bot_in = 0.0
        for cat, val in zip(TOP_CATS, small_vals):
            if val < 1:
                bot_in += val
                continue
            color = FAILURE_COLORS[cat]
            ax_in.bar(0, val, bottom=bot_in, color=color,
                      width=0.6, edgecolor="white", linewidth=0.4)
            if val >= 1:
                txt_color = "white" # if val >= 15 else "#111111"
                ax_in.text(0, bot_in + val / 2, str(int(val)),
                           ha="center", va="center",
                           fontsize=7, fontweight="bold", color=txt_color)
            bot_in += val

        ax_in.set_ylim(0, max(small_total, 1) * 1)  # own scale per inset
        ax_in.set_xlim(-0.5, 0.5)
        ax_in.set_xticks([])
        ax_in.tick_params(axis="y", labelsize=6, pad=1)
        # ax_in.set_title(MODE_LABELS.get(mode, mode), fontsize=7, pad=2,
                        # fontweight="bold", color="#444444")
        for spine in ax_in.spines.values():
            spine.set_edgecolor("#AAAAAA")
            spine.set_linewidth(0.6)

        # Bracket on main bar: dashed rectangle around small-cat region
        ax.add_patch(plt.Rectangle(
            (xi - bar_w / 2, base_top),
            bar_w, bar_top - base_top,
            linewidth=1.0, edgecolor="#555555",
            facecolor="none", linestyle="--", zorder=6,
        ))

        # Arrow from bracket right edge to inset left edge (in data coords)
        ax.annotate(
            "",
            xy=(bar_right_data + 0.02, (base_top + bar_top) / 2),
            xytext=(bar_right_data + 0.08, (base_top + bar_top) / 2),
            xycoords="data", textcoords="data",
            arrowprops=dict(arrowstyle="-|>", color="#555555",
                            lw=1.0, mutation_scale=8),
        )

    plt.subplots_adjust(bottom=0.15)
    out_path = os.path.join(output_dir, "failure_reason_stacked.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.savefig(os.path.splitext(out_path)[0] + ".pdf", bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


# ──────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ──────────────────────────────────────────────────────────────────────────────
def run_failure_reason_pipeline():
    base_dir   = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/failure_reason_analysis"
    os.makedirs(output_dir, exist_ok=True)

    mode_order = get_mode_order()

    # ── load & classify ──────────────────────────────────────────────────────
    master_df = load_failure_data(base_dir)

    if master_df.empty:
        print(
            "No failed episode data found.\n"
            "Check that metrics.csv files exist and contain:\n"
            "  'Success', 'Steps', 'Last decision reason' columns."
        )
        return

    master_df["Experiment_Mode"] = pd.Categorical(
        master_df["Experiment_Mode"], categories=mode_order, ordered=True
    )

    # ── save assimilated CSV ─────────────────────────────────────────────────
    csv_path = os.path.join(output_dir, "failure_reasons_assimilated.csv")
    master_df.to_csv(csv_path, index=False)
    print(f"  CSV saved: {csv_path}  ({len(master_df)} failed episodes)")

    # ── aggregate counts ─────────────────────────────────────────────────────
    reason_counts = (
        master_df
        .groupby(["Experiment_Mode", "Failure_Category"], observed=True)
        .size()
        .reset_index(name="Count")
    )

    # ── console summary ──────────────────────────────────────────────────────
    print("\n  Failure breakdown:")
    for mode in mode_order:
        sub = reason_counts[reason_counts["Experiment_Mode"] == mode]
        if sub.empty:
            continue
        total = sub["Count"].sum()
        print(f"\n    {MODE_LABELS.get(mode, mode)}  (total failed: {total})")
        for _, row in sub.sort_values("Count", ascending=False).iterrows():
            pct = 100 * row["Count"] / total if total > 0 else 0
            print(f"      {row['Failure_Category']:<30} {int(row['Count']):>4}  ({pct:.1f}%)")
    print()

    # ── plots ────────────────────────────────────────────────────────────────
    plot_terminal_bar(reason_counts, mode_order, output_dir)
    plot_budget_bar(reason_counts, mode_order, output_dir)
    plot_stacked_overview(master_df, mode_order, output_dir)

    print("Failure reason plots saved.")


if __name__ == "__main__":
    run_failure_reason_pipeline()