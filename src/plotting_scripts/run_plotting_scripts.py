import subprocess

plotting_scripts = [
    "src/plotting_scripts/plot_success_rates.py", "src/plotting_scripts/plot_spl_distribution.py",
    "src/plotting_scripts/plot_soft_spl_distribution.py", "src/plotting_scripts/plot_collision_distribution.py",
    "src/plotting_scripts/plot_category_success.py", "src/plotting_scripts/plot_category_success.py",
    "src/plotting_scripts/plot_state_mode_chart.py", "src/plotting_scripts/plot_state_switching.py",
    "src/plotting_scripts/plot_recovery_analysis.py", "src/plotting_scripts/plot_failure_reasons.py",
    "src/plotting_scripts/plot_stuck_events.py", "src/plotting_scripts/plot_vision_confirmation_entry.py",
    "src/plotting_scripts/plot_confirmation_success.py", "src/plotting_scripts/plot_confirmation_steps_distribution.py",
    "src/plotting_scripts/plot_first_detection_distribution.py", "src/plotting_scripts/plot_detection_to_termination.py",
    "src/plotting_scripts/plot_vision_loss.py", "src/plotting_scripts/plot_category_success.py",
    "src/plotting_scripts/plot_difficulty_analysis.py"
]

def run_plotting_scripts():
    for script in plotting_scripts:
        try:
            subprocess.run([sys.executable, script], check=True)
        except Exception:
            print(f"📉 Plotting Failed for {script}")
            
if __name__ == "__main__":
    run_plotting_scripts()