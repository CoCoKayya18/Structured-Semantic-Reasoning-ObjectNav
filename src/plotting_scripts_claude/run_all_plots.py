"""
run_all_plots.py  - master runner
Every script saves its CSV before plotting, so you can inspect the data independently.
"""
import sys, os, subprocess, time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

PLOTTING_SCRIPTS = [
    # Primary performance metrics
    "plot_success_rates.py",
    "plot_spl_distribution.py",
    "plot_soft_spl_distribution.py",
    "plot_baseline_comparison.py",
    # Efficiency
    "plot_steps_to_success.py",
    "plot_episode_spl_scatter.py",
    # "plot_difficulty_analysis.py",
    # Failure analysis
    "plot_failure_reasons.py",           # produces timeout + non-timeout separately
    "plot_failure_proximity.py",
    # Safety and robustness
    "plot_collision_distribution.py",
    "plot_stuck_events.py",
    "plot_recovery_analysis.py",
    # Internal state behavior
    "plot_state_mode_chart.py",
    "plot_state_switching.py",
    # Visual perception
    "plot_vision_loss_mean.py",          # SPLIT: mean bar standalone
    "plot_vision_loss_distribution.py",  # SPLIT: distribution standalone (capped x-axis)
    "plot_first_detection_distribution.py",
    "plot_detection_to_termination.py",
    # Confirmation behavior
    "plot_confirmation_entries.py",      # SPLIT: lollipop standalone
    "plot_confirmation_steps_distribution.py",  # SPLIT: boxplot standalone
    "plot_confirmation_success.py",
    # Category analysis
    "plot_category_success.py",
]

def run_all():
    results = {"success": [], "failed": [], "skipped": []}
    total = len(PLOTTING_SCRIPTS)
    print(f"\n{'='*60}\n  Running {total} plotting scripts\n{'='*60}\n")

    for i, script_name in enumerate(PLOTTING_SCRIPTS, start=1):
        script_path = os.path.join(SCRIPT_DIR, script_name)
        prefix = f"[{i:02d}/{total}]"

        if not os.path.exists(script_path):
            print(f"{prefix} SKIP  {script_name}  (file not found)")
            results["skipped"].append(script_name); continue

        print(f"{prefix} RUN   {script_name} ...", end="", flush=True)
        t0 = time.time()
        try:
            proc = subprocess.run([sys.executable, script_path],
                      capture_output=False, text=True, timeout=300)
            elapsed = time.time() - t0
            if proc.returncode == 0:
                print(f"  OK  ({elapsed:.1f}s)"); results["success"].append(script_name)
            else:
                print(f"  FAIL ({elapsed:.1f}s)")
                print(f"       {proc.stderr.strip()[:200]}")
                results["failed"].append(script_name)
        except subprocess.TimeoutExpired:
            print(f"  TIMEOUT"); results["failed"].append(script_name)
        except Exception as e:
            print(f"  ERROR: {e}"); results["failed"].append(script_name)

    print(f"\n{'='*60}")
    print(f"  Done: {len(results['success'])} OK, {len(results['failed'])} failed, {len(results['skipped'])} skipped")
    if results["failed"]:
        print(f"\n  Failed:")
        for s in results["failed"]: print(f"    - {s}")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    run_all()
