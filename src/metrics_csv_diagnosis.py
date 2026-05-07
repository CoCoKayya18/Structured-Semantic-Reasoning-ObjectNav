"""
diagnose_episode_counts.py
Run this directly: python diagnose_episode_counts.py
"""
import os
import pandas as pd

base_dir   = "/workspace/data/VLNAgent"
mode_order = ["hybrid", "map_only", "vision_only"]

scene_counts = {}  # mode -> {scene_id -> n_rows}

for mode in mode_order:
    mode_path = os.path.join(base_dir, mode)
    scene_counts[mode] = {}
    for scene in sorted(os.listdir(mode_path)):
        scene_path = os.path.join(mode_path, scene)
        csv_path   = os.path.join(scene_path, "metrics.csv")
        if not os.path.exists(csv_path):
            scene_counts[mode][scene] = None   # missing file
        else:
            try:
                df = pd.read_csv(csv_path)
                scene_counts[mode][scene] = len(df)
            except Exception as e:
                scene_counts[mode][scene] = f"ERROR: {e}"

# All scenes across all modes
all_scenes = sorted(set(
    s for m in mode_order for s in scene_counts[m]
))

print(f"\n{'Scene':<35} {'hybrid':>8} {'map_only':>10} {'vision_only':>12}")
print("-" * 70)
for scene in all_scenes:
    counts = [scene_counts[m].get(scene, "MISSING") for m in mode_order]
    # Flag rows that differ across modes
    valid  = [c for c in counts if isinstance(c, int)]
    flag   = " <--" if len(set(valid)) > 1 or any(c is None for c in counts) else ""
    print(f"{scene:<35} {str(counts[0]):>8} {str(counts[1]):>10} {str(counts[2]):>12}{flag}")

print("\n=== Totals ===")
for mode in mode_order:
    total = sum(v for v in scene_counts[mode].values() if isinstance(v, int))
    missing = [s for s, v in scene_counts[mode].items() if v is None]
    print(f"  {mode:<14} total={total}  missing_csvs={missing}")