"""
run_all_plots.py
================
Master runner that executes every plotting script in the correct order.
Run from the repo root with:  python src/plotting_scripts/run_all_plots.py

Scripts are grouped by analysis type.
New scripts added compared to original run_plotting_scripts.py:
  - plot_baseline_comparison.py   (RQ2 key figure - was missing)
  - plot_episode_spl_scatter.py   (episode-level efficiency scatter)
  - plot_failure_proximity.py     (failure DtG KDE - replaces old geodesic histogram)

Scripts REMOVED or MERGED vs. original:
  - plot_geodesic_distance_failure_histogram.py: merged into plot_failure_proximity.py
  - vision_loss_histogram.py: merged into plot_vision_loss.py (now dual-panel)
"""

import sys
import os
import subprocess
import time

# Resolve script directory relative to this runner
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

PLOTTING_SCRIPTS = [
    # --- Primary performance metrics ---
    "plot_success_rates.py",
    "plot_spl_distribution.py",
    "plot_soft_spl_distribution.py",
    "plot_baseline_comparison.py",       # NEW: RQ2 - compare vs. published baselines

    # --- Efficiency and trajectory ---
    "plot_steps_to_success.py",
    "plot_episode_spl_scatter.py",       # NEW: episode-level SPL vs. steps scatter
    "plot_difficulty_analysis.py",       # uses benchmark DtG only; skips if unavailable

    # --- Failure analysis ---
    "plot_failure_reasons.py",
    "plot_failure_proximity.py",         # KDE of final distance at failure

    # --- Safety and robustness ---
    "plot_collision_distribution.py",
    "plot_stuck_events.py",
    "plot_recovery_analysis.py",

    # --- Internal state behavior ---
    "plot_state_mode_chart.py",
    "plot_state_switching.py",

    # --- Visual perception ---
    "plot_vision_loss.py",
    "plot_first_detection_distribution.py",
    "plot_detection_to_termination.py",

    # --- Confirmation behavior ---
    "plot_vision_confirmation_entry.py",
    "plot_confirmation_success.py",
    "plot_confirmation_steps_distribution.py",

    # --- Category / semantic analysis ---
    "plot_category_success.py",
]


def run_all():
    results = {"success": [], "failed": [], "skipped": []}
    total = len(PLOTTING_SCRIPTS)

    print(f"\n{'='*60}")
    print(f"  Running {total} plotting scripts")
    print(f"{'='*60}\n")

    for i, script_name in enumerate(PLOTTING_SCRIPTS, start=1):
        script_path = os.path.join(SCRIPT_DIR, script_name)
        prefix = f"[{i:02d}/{total}]"

        if not os.path.exists(script_path):
            print(f"{prefix} SKIP  {script_name}  (file not found)")
            results["skipped"].append(script_name)
            continue

        print(f"{prefix} RUN   {script_name} ...", end="", flush=True)
        t0 = time.time()
        try:
            proc = subprocess.run(
                [sys.executable, script_path],
                capture_output=True,
                text=True,
                timeout=300,
            )
            elapsed = time.time() - t0
            if proc.returncode == 0:
                print(f"  OK  ({elapsed:.1f}s)")
                results["success"].append(script_name)
            else:
                print(f"  FAIL ({elapsed:.1f}s)")
                print(f"       stderr: {proc.stderr.strip()[:200]}")
                results["failed"].append(script_name)
        except subprocess.TimeoutExpired:
            print(f"  TIMEOUT (>300s)")
            results["failed"].append(script_name)
        except Exception as e:
            print(f"  ERROR: {e}")
            results["failed"].append(script_name)

    print(f"\n{'='*60}")
    print(f"  Done: {len(results['success'])} OK, "
          f"{len(results['failed'])} failed, "
          f"{len(results['skipped'])} skipped")
    if results["failed"]:
        print(f"\n  Failed scripts:")
        for s in results["failed"]:
            print(f"    - {s}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    run_all()
