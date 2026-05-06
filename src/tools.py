import json
import os
import shutil
import math
import numpy as np
import open3d as o3d
import heapq
import matplotlib.pyplot as plt
# Headless plotting safety
plt.switch_backend('Agg') 
from scipy.spatial import KDTree
from scipy.spatial.transform import Rotation as R
import quaternion  
import cv2
import re
import random
import cv2
import os
import glob
import csv
import subprocess
import argparse

class MetricLogger:
    def __init__(self, filepath):
        self.filepath = filepath
        self.filename = os.path.join(self.filepath, "metrics.csv")

    def log(self, scene_id, episode_id, goal, metrics, steps, path_length, last_agent_state, last_decision_reason, agent_final_pose, ground_truth_goal_pose, euclidean_error, min_viewpoint_dist, geodesic_viewpoint_distance, geodesic_centroid_distance):
        
        # Initialize file with headers if it doesn't exist
        if not os.path.exists(self.filename):
            with open(self.filename, mode='w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    "Scene_ID", "Episode_ID", "Goal_Object", 
                    "Success", "SPL", "Soft_SPL", "Dist_to_Goal", 
                    "Steps", "Collisions", "Path_Length", "Last agent state", 
                    "Last decision reason", "Agent final position", "Ground truth goal position", 
                    "Euclidean Centroid distance", "Geodesic Centroid Distance", 
                    "Viewpoint euclidic distance", "Viewpoint geodesic distance"
                ])
        
        with open(self.filename, mode='a', newline='') as f:
            writer = csv.writer(f)
            
            # Extract metrics safely
            success = metrics.get('success', 0.0)
            spl = metrics.get('spl', 0.0)
            soft_spl = metrics.get('soft_spl', 0.0)
            dist = metrics.get('distance_to_goal', -1.0)
            
            
            col_data = metrics.get('collisions')
            collisions = col_data.get('count', 0) if isinstance(col_data, dict) else col_data
            
            writer.writerow([
                scene_id, episode_id, goal,
                success, spl, soft_spl, dist,
                steps, collisions, path_length, 
                last_agent_state, last_decision_reason, 
                agent_final_pose, ground_truth_goal_pose, 
                euclidean_error, geodesic_centroid_distance, 
                min_viewpoint_dist, geodesic_viewpoint_distance
            ])
            
        print(f"📝 Saved metrics for {episode_id} to CSV.")
        
    def log_internal_metrics(self, episode_id, current_step, internal_metrics):
        
        step_dir = os.path.join(self.filepath, episode_id, "internal_metrics")
        os.makedirs(step_dir, exist_ok=True)
        
        internal_metrics_file = os.path.join(step_dir, "internal_metrics.csv")
        
        if not os.path.exists(internal_metrics_file):
            with open(internal_metrics_file, mode='w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    "Current step", "Current State", "Stuck counter", "Stuck events", 
                    "Recovery successes", "Recovery failures", "Failure reason", 
                    "Steps in Initialization", "Steps in Map Tracking", 
                    "Steps in Vision Tracking", "Steps in Vision Confirmation",
                    "Steps in Recovery", "Steps in Vision Exploration",
                    "State Switches", "State switch triggers", "A-Star Failures", 
                    "Vision Candidate Switches", "Map Candidate Switches", "Sampling Failures"
                ])
        
        with open(internal_metrics_file, "a", newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                current_step,
                internal_metrics.get("current_state", 0),
                internal_metrics.get("stuck_counter", 0),
                internal_metrics.get("stuck_events", 0),
                internal_metrics.get("recovery_successes", 0),
                internal_metrics.get("recovery_failures", 0),
                internal_metrics.get("failure_reason", ""),
                internal_metrics.get("Steps_in_initialization", 0),
                internal_metrics.get("Steps_in_map_tracking", 0),
                internal_metrics.get("Steps_in_vision_tracking", 0),
                internal_metrics.get("Steps_in_vision_confirmation", 0),
                internal_metrics.get("Steps_in_recovery", 0),
                internal_metrics.get("Steps_in_vision_exploration", 0),
                internal_metrics.get("State_switches", 0),
                internal_metrics.get("State_switch_triggers", 0),
                internal_metrics.get("A-Star_failures", 0),
                internal_metrics.get("Vision_candidate_switches", 0),
                internal_metrics.get("Map_candidate_switches", 0),
                internal_metrics.get("Sampling_failures", 0)
            ])

class DebugLogger:
    def __init__(self, debug_root):
        print(f"📝 Initializing Debug Logger at {debug_root}")
        self.root = os.path.join(debug_root, "debug_logs")
        self.step_count = 0
        self.log_file_path = os.path.join(self.root, "all_logs.txt")
        if os.path.exists(self.root): shutil.rmtree(self.root)
        os.makedirs(self.root, exist_ok=True)
        with open(self.log_file_path, "w", encoding="utf-8") as f: f.write("=== VLN LOG ===\n\n")

    def log_perception(self, current_step, target_perception_prompt, target_perception_answer_raw, target_perception_answer_json, general_perception_prompt, general_perception_answer_raw, rgb_image_path, currentTrackList):
        self.step_count = current_step
        step_dir = os.path.join(self.root, f"Step_{self.step_count:03d}")
        os.makedirs(step_dir, exist_ok=True)
        
        # if os.path.exists(rgb_image_path): 
        #     shutil.copy(rgb_image_path, os.path.join(step_dir, "view.png"))
        # if os.path.exists("debug_lidar.png"): 
        #     shutil.copy("debug_lidar.png", os.path.join(step_dir, "lidar_collision_check.png"))
            
        with open(os.path.join(step_dir, "target_perception_prompt.txt"), "w", encoding="utf-8") as f: f.write(target_perception_prompt)
        with open(os.path.join(step_dir, "target_perception_response.txt"), "w", encoding="utf-8") as f: f.write(target_perception_answer_raw)
        with open(os.path.join(step_dir, "general_perception_prompt.txt"), "w", encoding="utf-8") as f: f.write(general_perception_prompt)
        with open(os.path.join(step_dir, "general_perception_response.txt"), "w", encoding="utf-8") as f: f.write(general_perception_answer_raw)

        draw_boundingbox(rgb_image_path, target_perception_answer_json.get("bbox", []), save_path=os.path.join(step_dir, "perception_overlay.png"))
        
        # 4. Save Tracker State (.txt)
        track_file_path = os.path.join(step_dir, "tracker_state.txt")
        with open(track_file_path, "w", encoding="utf-8") as f:
            f.write(f"=== TRACKER STATE (Step {self.step_count}) ===\n")
            f.write(f"Total Tracks: {len(currentTrackList)}\n")
            f.write("-" * 40 + "\n")
            
            if not currentTrackList:
                f.write("No active tracks.\n")
            else:
                # Sort by score for better readability
                sorted_tracks = sorted(currentTrackList, key=lambda t: t.score, reverse=True)
                
                for track in sorted_tracks:
                    status = "✅ CONFIRMED" if track.confirmed else "❓ CANDIDATE"
                    t_id = id(track) % 1000
                    bbox_str = f"[{int(track.ema_bbox[0])}, {int(track.ema_bbox[1])}, {int(track.ema_bbox[2])}, {int(track.ema_bbox[3])}]"
                    
                    f.write(f"ID: {t_id} | {status}\n")
                    f.write(f"  Score: {track.score:.2f} | Hits: {track.hits} | Misses: {track.misses}\n")
                    f.write(f"  BBox:  {bbox_str}\n")
                    f.write("-" * 40 + "\n")
                    
    def log_decision(self, current_step, decision_prompt, decision_response_raw, context_data, next_state, decision_reason):
        step_dir = os.path.join(self.root, f"Step_{current_step:03d}_decision")
        os.makedirs(step_dir, exist_ok=True)
            
        with open(os.path.join(step_dir, "decision_prompt.txt"), "w", encoding="utf-8") as f: f.write(decision_prompt)
        with open(os.path.join(step_dir, "decision_response.txt"), "w", encoding="utf-8") as f: f.write(decision_response_raw)
        with open(os.path.join(step_dir, "decision_context.json"), "w", encoding="utf-8") as f: json.dump(context_data, f, indent=4, ensure_ascii=False)
        with open(os.path.join(step_dir, "decision_summary.txt"), "w", encoding="utf-8") as f: 
            f.write(f"Next State: {next_state}\n")
            f.write(f"Decision Reason: {decision_reason}\n")
                    
    def log_confirmation(self, current_step, target_confirmation_prompt, target_confirmation_answer_raw, target_confirmation_answer_json, rgb_image_path):
        step_dir = os.path.join(self.root, f"Step_{current_step:03d}_confirmation")
        os.makedirs(step_dir, exist_ok=True)
            
        with open(os.path.join(step_dir, "target_confirmation_prompt.txt"), "w", encoding="utf-8") as f: f.write(target_confirmation_prompt)
        with open(os.path.join(step_dir, "target_confirmation_response.txt"), "w", encoding="utf-8") as f: f.write(target_confirmation_answer_raw)

        draw_boundingbox(rgb_image_path, target_confirmation_answer_json.get("bbox", []), save_path=os.path.join(step_dir, "confirmation_overlay.png"))
            
# 4. DUALMAP HANDLER
class DualMapHandler:
    def __init__(self, sim_instance, dualmap_root=""):
        self.current_scene_id = None
        self.pcd_tree = None
        self.pcd_points = None
        
        self.objects = []
        self.floor_coordinates = []
        self.floor_grids = {}
        
        self.last_search_goal = None
        self.candidates = []
        self.checked_candidates = []
        self.candidate_switches = 0
        self.cluster_inventory = {}
        
        self.locked_target = None 
        self.lock_age = 0        
        self.root = dualmap_root
        
        self.live_map = None
        
        self.is_map_loaded = False
        
        self.sim_instance = sim_instance

    def load_map(self, scene_id, use_ground_truth=False):
        if self.current_scene_id != scene_id:
            self.objects = []
            self.floor_coordinates = [] 
            self.floor_grids = {}
            self.candidates = []
            self.checked_candidates = []
            self.cluster_inventory = {}
            self.locked_target = None
            self.lock_age = 0        
            self.candidate_switches = 0

        if self.current_scene_id == scene_id: return
        
        # 1. Define Rotation Matrix ONCE
        rotation_fix = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
        print(f"🗺️  Loading Map from {self.root}")

        # 2. Load and Rotate Point Cloud
        pcd_path = os.path.join(self.root, scene_id, "layout.pcd")
        if os.path.exists(pcd_path):
            try:
                pcd = o3d.io.read_point_cloud(pcd_path)
                pts = np.asarray(pcd.points)
                
                # Apply rotation
                pts = pts @ rotation_fix.T 
                
                self.pcd_points = pts
                self.pcd_tree = KDTree(pts)
                
                # --- AUTO-DETECT FLOORS ---
                # 1. Extract just the Y (Height) column
                y_coords = pts[:, 1]
                
                # Histogram (5cm buckets for precision)
                hist, bin_edges = np.histogram(y_coords, bins=200, range=(-5.0, 5.0))
                
                # Dynamic Thresholding
                # A peak requires to have at least 15% of the MAX point count found.
                max_points = np.max(hist)
                threshold = max_points * 0.15 
                
                print(f"🏢 [AUTO-DETECT] Max Peak: {max_points} pts | Threshold: {threshold:.0f} pts")
                
                floor_indices = np.where(hist > threshold)[0]
                
                # Store candidates as tuples: (Height, PointCount)
                floor_candidates = []
                for idx in floor_indices:
                    height = (bin_edges[idx] + bin_edges[idx+1]) / 2.0
                    count = hist[idx]
                    floor_candidates.append({'h': height, 'c': count})
                
                # Merge Close Peaks
                merged_floors = []
                
                if floor_candidates:
                    # Sort by height first
                    floor_candidates.sort(key=lambda x: x['h'])
                    
                    current_peak = floor_candidates[0]
                    
                    for i in range(1, len(floor_candidates)):
                        next_peak = floor_candidates[i]
                        
                        # Check distance
                        if abs(next_peak['h'] - current_peak['h']) < 2.0:
                            # CONFLICT: Too close! Keep the dominant one.
                            if next_peak['c'] > current_peak['c']:
                                current_peak = next_peak # Switch to the stronger signal
                            # Else: keep current, discard next
                        else:
                            # Distance is large -> Confirm current, start new
                            merged_floors.append(current_peak['h'])
                            current_peak = next_peak
                    
                    # Append the final one
                    merged_floors.append(current_peak['h'])

                self.floor_coordinates = merged_floors
                print(f"🏢 [AUTO-DETECT] Final Valid Floors: {len(merged_floors)}")
                for f in merged_floors:
                     print(f"   ✅ Y={f:.2f}m")
                # -------------------------------
                
                 # Store grids by index: {0: grid_data, 1: grid_data}
        
                print("🗺️  Pre-computing Navigation Grids...")
                for i, floor_h in enumerate(self.floor_coordinates):
                    grid, ox, oz, res = self.create_floor_grid(self.pcd_points, floor_h, 0.05, 0.35, os.path.join(self.root, scene_id, "agent_map", f"floor_{i}_grid.png"))
                    
                    if grid is not None:
                        self.floor_grids[i] = {
                            "grid": grid,
                            "origin_x": ox,
                            "origin_z": oz,
                            "resolution": res,
                            "height": floor_h
                        }
                        
                    rows, cols = grid.shape
                    width_m = cols * res
                    height_m = rows * res
                    
                    # 3. Generate Truth (requires sim instance)
                    # You might need to pass 'sim' to load_map or access it via self.sim
                    truth_grid = self.generate_navmesh_grid(
                        self.sim_instance, 
                        ox, oz, 
                        width_m, height_m, 
                        floor_h, # The current floor height
                        res,
                        save_path=(os.path.join(self.root, scene_id, "agent_map", f"floor_{i}_groundTruth_grid.png"))
                    )
                
                print(f"🗺️  LiDAR Ready: {len(pts)} points.")
            except Exception as e:
                print(f"⚠️ PCD Load Failed: {e}")
        
        # 3. Load and Rotate Objects
        nav_path = os.path.join(self.root, scene_id, "agent_map", "nav_graph.json")
        if not os.path.exists(nav_path):
            nav_path = os.path.join(self.root, scene_id, "agent_map", "agent_map_summary.json")

        if os.path.exists(nav_path):
            with open(nav_path) as f: 
                data = json.load(f)
                # Handle different JSON structures safely
                raw_objects = data.get('nodes', data.get('objects', []))
                print(f"🗺️  Raw Objects Loaded: {len(raw_objects)}.") 
            
            self.objects = []
            for obj in raw_objects:
                raw_pos = np.array(obj['position']) # [x, y, z]
                
                # APPLY SAME ROTATION MATRIX
                fixed_pos = raw_pos @ rotation_fix.T
                
                # Convert back to list if needed, or keep as numpy
                obj['position'] = fixed_pos.tolist()
                
                # Fix the 'category' vs 'label' issue here while we are at it
                if 'label' in obj and 'category' not in obj:
                    obj['category'] = obj['label']
                
                if 'uid' in obj and 'id' not in obj:
                    obj['id'] = obj['uid']
                    
                obj_height = fixed_pos[1]
                
                # Find the closest floor in our detected list
                closest_floor_h = min(self.floor_coordinates, key=lambda f: abs(f - obj_height))
                
                # Save the INDEX (0, 1, 2...)
                obj['floor_index'] = self.floor_coordinates.index(closest_floor_h)
                
                self.objects.append(obj)
                
                
            # 4. Group Objects into Room Clusters (The "Topological Memory")
            for obj in self.objects:
                r_id = obj.get('room_id', 'unknown_room')
                
                if r_id not in self.cluster_inventory:
                    self.cluster_inventory[r_id] = {
                        "objects": set(),
                        "positions": [],
                        "floor": obj.get('floor_index', 0),
                        "visited": False
                    }
                
                # Add semantic info
                self.cluster_inventory[r_id]["objects"].add(obj.get('category', 'item'))
                # Store position for centroid calculation
                self.cluster_inventory[r_id]["positions"].append(obj['position'])

            # Calculate the Centroid (The navigation target for each room)
            for r_id, data in self.cluster_inventory.items():
                pts = np.array(data["positions"])
                centroid = np.mean(pts, axis=0)
                data["nav_goal"] = centroid.tolist()
                # Clean up raw positions to save memory
                del data["positions"] 
            
            
            print(f"📦 Objects Loaded: {len(self.objects)}.")
            print(f"🏠 Grouped {len(self.objects)} objects into {len(self.cluster_inventory)} rooms.")
        
        self.current_scene_id = scene_id
        
    def get_room_contents(self):
        room_info = {}
        for r_id, data in self.cluster_inventory.items():
            room_info[r_id] = {
                "objects": list(data["objects"]),
                "floor": data["floor"],
                "visited": data.get("visited", False)
            }
            
            print(f"   🏠 Room '{r_id}': Floor {data['floor']} | Objects: {', '.join(data['objects'])}")
        return room_info
        
    def create_floor_grid(self, points, floor_height, grid_res=0.05, robot_radius=0.4, save_path=None):
        """
        Generates a 2D occupancy grid for a specific floor level.
        Robust version with type casting.
        """
        # 1. Type Safety (The Fix)
        # Ensure points are standard float numpy array
        points = np.asarray(points, dtype=np.float64) 
        floor_height = float(floor_height)
        grid_res = float(grid_res)

        # 2. Slice points vertically (Context: Knee to Head height)
        # We look for walls between 0.375m and 1.8m above the floor
        # Backup: 0.375
        mask_y = (points[:, 1] > floor_height + 0.1) & (points[:, 1] < floor_height + 1.8)
        local_pts = points[mask_y]
        
        if len(local_pts) == 0:
            print(f"⚠️ Floor at {floor_height:.2f}m seems empty/flat. Returning blank grid.")
            return None, 0.0, 0.0, grid_res

        # 3. Determine Grid Bounds
        min_x = np.min(local_pts[:, 0])
        max_x = np.max(local_pts[:, 0])
        min_z = np.min(local_pts[:, 2])
        max_z = np.max(local_pts[:, 2])
        
        # Add padding (2 meters buffer)
        padding = 2.0
        min_x -= padding
        max_x += padding
        min_z -= padding
        max_z += padding
        
        width_m = max_x - min_x
        height_m = max_z - min_z
        
        # 4. Create Grid
        grid_w = int(np.ceil(width_m / grid_res))
        grid_h = int(np.ceil(height_m / grid_res))
        
        grid = np.zeros((grid_h, grid_w), dtype=np.uint8)
        
        # 5. Fill Obstacles
        # Calculate indices (Type safe division)
        # We subtract min_x to shift the world to 0,0 grid coordinates
        idx_x = np.floor((local_pts[:, 0] - min_x) / grid_res).astype(int)
        idx_z = np.floor((local_pts[:, 2] - min_z) / grid_res).astype(int)
        
        # Clip safe to prevent out-of-bounds
        idx_x = np.clip(idx_x, 0, grid_w - 1)
        idx_z = np.clip(idx_z, 0, grid_h - 1)
        
        # Mark occupied cells
        grid[idx_z, idx_x] = 1 
        
        close_kernel = np.ones((3, 3), np.uint8)
        grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, close_kernel)
        
        # 6. Inflate Walls (Safety Margin)
        kernel_size = int(np.ceil(robot_radius / grid_res))
        # pixels_radius = int(np.ceil(robot_radius / grid_res))
        # kernel_size = (pixels_radius * 2) + 1
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        
        inflated_grid = cv2.dilate(grid, kernel, iterations=1)
        
        # print(f"   🗺️ Generated Grid for Y={floor_height:.2f}: {grid_w}x{grid_h} cells.")
        
        # --- 7. SAVE DEBUG IMAGE ---
        if save_path:
            # Scale 0/1 to 0/255 (Black background, White walls)
            debug_img = ((1 - inflated_grid) * 255).astype(np.uint8)
            debug_img = cv2.flip(debug_img, 0) # Flip to match map orientation
            # cv2.imwrite(save_path, debug_img)
            # print(f"   💾 Saved Grid Map to: {save_path}")
        
        return inflated_grid, min_x, min_z, grid_res
    
    def generate_navmesh_grid(self, sim, origin_x, origin_z, width_m, height_m, y_height, resolution=0.05, save_path=None):
        """
        Generates a ground-truth grid by querying the Habitat NavMesh.
        This tells you EXACTLY where the robot is allowed to walk.
        """
        import cv2
        import numpy as np
        
        cols = int(np.ceil(width_m / resolution))
        rows = int(np.ceil(height_m / resolution))
        
        # Initialize as Black (Occupied)
        grid = np.zeros((rows, cols), dtype=np.uint8)
        
        # print(f"🔍 Generating NavMesh Truth Grid ({cols}x{rows})...")
        
        # We scan the grid and query the pathfinder
        # Optimization: We can query batches, but a simple loop is fine for debugging
        for r in range(rows):
            for c in range(cols):
                # Convert Grid -> World
                wx = origin_x + (c * resolution)
                wz = origin_z + (r * resolution)
                
                # Check Navigability
                # We check the exact point at the floor height
                point = np.array([wx, y_height, wz], dtype=np.float32)
                
                # is_navigable returns True if the point is on the navmesh
                # We use a small radius padding to be safe
                if sim.pathfinder.is_navigable(point, max_y_delta=0.5):
                    grid[r, c] = 255 # White (Free)
        
        # Invert to match your Occupancy standard (0=Free, 1=Occupied)?
        # Your current map uses 0=Free (Black) and 1=Occupied (White) visually?
        # Let's stick to visual standard: White=Free (255), Black=Wall (0) for the image.
        
        # if save_path:
            # cv2.imwrite(save_path, grid)
            # print(f"✅ NavMesh Grid saved to: {save_path}")
            
        return grid
    
    def load_ground_truth_map(self, scene_id):
        """
        Overwrites PCD grids with NavMesh data while keeping the PCD 'Zoom'.
        """
        print(f"🔮 Oracle Mode: Overwriting PCD with NavMesh for {scene_id}")

        # 1. We keep your existing floor coordinates from the PCD load
        # This ensures objects already matched to floors stay matched.
        
        for i, floor_h in enumerate(self.floor_coordinates):
            # 2. Call create_floor_grid once just to get the PCD 'Zoom' bounds
            # This gives us the exact ox, oz, and pixel dimensions of the house
            pcd_grid, ox, oz, res = self.create_floor_grid(
                self.pcd_points, floor_h, 0.05, 0.4
            )
            
            if pcd_grid is None: continue
                
            # Get exact pixel rows/cols and physical meters from the PCD grid
            rows, cols = pcd_grid.shape
            width_m = cols * res
            height_m = rows * res

            # 3. Use your ORIGINAL generate_navmesh_grid function
            # This will now scan only the 'PCD Area' but use 'NavMesh' truth.
            truth_grid_raw = self.generate_navmesh_grid(
                self.sim_instance, 
                ox, oz, 
                width_m, height_m, 
                floor_h,
                res,
                save_path=os.path.join(self.root, scene_id, "agent_map", f"floor_{i}_GT_SYNCED.png")
            )
            
            # 4. Final Conversion and Overwrite
            # We convert: 255 (Navigable) -> 0 (Free), 0 (Wall) -> 1 (Occupied)
            # Then we dilate to match your robot safety margin
            grid_01 = np.where(truth_grid_raw == 255, 0, 1).astype(np.uint8)
            
            kernel_size = int(np.ceil(0.4 / res)) # Robot Radius = 0.4
            final_grid = cv2.dilate(grid_01, np.ones((kernel_size, kernel_size), np.uint8))
            
            self.floor_grids[i] = {
                "grid": final_grid,
                "origin_x": ox,
                "origin_z": oz,
                "resolution": res,
                "height": floor_h
            }
        
        print(f"✅ Oracle Overwrite Complete. Maps are now perfectly aligned with PCD.")

    def check_pcd_collision(self, pose, save_path):
        if self.pcd_tree is None: return False, "No Map"
        rx, ry, rz, h = pose['x'], pose['y'], pose['z'], pose['heading']
        rad = math.radians(h)
        
        idxs = self.pcd_tree.query_ball_point([rx, ry, rz], 1.5)
        if not idxs: return False, "CLEAR"
        
        local = self.pcd_points[idxs]
        mask = (local[:, 1] > ry + 0.2) & (local[:, 1] < ry + 1.5)
        local = local[mask]
        if len(local) == 0: return False, "CLEAR"
        
        centered = local - np.array([rx, ry, rz])
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        x_local = centered[:, 0]*cos_a - centered[:, 2]*sin_a
        z_local = centered[:, 0]*sin_a + centered[:, 2]*cos_a
        
        in_z = (z_local > -0.55) & (z_local < 0.10)
        in_x = (x_local > -0.25) & (x_local < 0.25)
        in_box = in_z & in_x
        hits = np.sum(in_box)
        
        plt.figure(figsize=(4, 4))
        plt.scatter(x_local, -z_local, s=1, c='gray', alpha=0.5)
        if hits > 0: plt.scatter(x_local[in_box], -z_local[in_box], s=10, c='red')
        plt.arrow(0, 0, 0, 0.2, head_width=0.05, fc='blue')
        plt.plot([-0.2, 0.2, 0.2, -0.2, -0.2], [0.6, 0.6, -0.1, -0.1, 0.6], 'g--')
        plt.title(f"LiDAR: {hits}")
        plt.savefig(os.path.join(save_path, "debug_lidar.png"))
        plt.close()

        if hits > 5:
            # --- THE FIX: CALCULATE OBSTACLE CENTER ---
            # Get the points that actually caused the collision
            hit_x = x_local[in_box]
            hit_z = z_local[in_box]
            
            # Average their location relative to robot
            obs_center_x = np.mean(hit_x)
            obs_center_z = np.mean(hit_z)
            
            # Return True AND the local coordinate of the block
            return True, (obs_center_x, obs_center_z)
        
        return False, "CLEAR"

    def get_semantic_context(self, pose, goal_name):
        """
        Stateful Context Manager:
        1. If we have a locked target, guide the agent to it.
        2. If not, search for the best candidate and lock it.
        """
        if not self.objects:
            return {"status": "NO_MAP_DATA"}

        # --- LOGIC A: NO LOCK? SEARCH NEW ---
        if self.locked_target is None:
            self.lock_age = 0
            print(f"🗺️ Map: searching for new candidate for '{goal_name}'...")
            self.find_all_candidates(pose, goal_name)
            # best_obj = self._find_best_candidate(pose, goal_name)
            
            if self.candidates:
                best_obj = self.candidates.pop(0) # Take the top one
                
                self.locked_target = best_obj
                self.candidate_switches += 1
                self.checked_candidates.append(best_obj) # Mark as finished/checked
                print(f"🗺️ Map: 🔒 LOCKED onto Candidate {len(self.checked_candidates)}/{len(self.candidates)+len(self.checked_candidates)}")
                print(f"   -> ID: {best_obj['id']} | Floor: {best_obj.get('floor_index')} | Pos: {best_obj['position']}")
            else:
                return {"status": "GOAL_NOT_IN_MAP"}
            
            # if best_obj:
            #     self.locked_target = best_obj
            #     print(f"🗺️ Map: 🔒 LOCKED onto target at {best_obj['position']}")
            # else:
            #     return {"status": "GOAL_NOT_IN_MAP"}

        # --- LOGIC B: CALCULATE NAV TO LOCKED TARGET ---
        target_pos = self.locked_target['position']
        category = self.locked_target['category']
        
        dist, bearing = self._calculate_nav_metrics(pose, target_pos)
        
        self.lock_age += 1
        
        return {
            "status": "FOUND",
            "target_coords": target_pos,
            "distance": dist,
            "bearing_diff": bearing,
            "found_category": category,
            "locked": True
        }
        
    def find_all_candidates(self, pose, goal_name):
        """
        Populates self.candidates with all unvisited objects matching the goal.
        Sorted by: Same Floor > Nearest Floor > Distance.
        """
        # 1. Check if Goal Changed -> Reset History
        target_label = goal_name.lower().replace("find the ", "").strip()
        
        if self.last_search_goal != target_label:
            print(f"🗺️ New Goal '{target_label}'. Resetting candidate history.")
            self.candidates = []
            self.checked_candidates = [] 
            self.last_search_goal = target_label

        # If we still have candidates pending, don't re-search yet
        if self.candidates:
            return

        # 2. Find Agent Floor
        agent_floor_idx = min(self.floor_coordinates, key=lambda f: abs(f - pose['y']))

        # 3. Filter Objects (Match Label + Not Checked)
        potential_candidates = []
        checked_ids = [c['id'] for c in self.checked_candidates]
        
        for obj in self.objects:
            # Name Match
            if target_label in obj['label'].lower():
                # History Check
                if obj['id'] not in checked_ids:
                    potential_candidates.append(obj)
        
        if not potential_candidates:
            self.candidates = []
            return

        # 4. Sort Logic (The "One After Another" Strategy)
        def priority_sort(obj):
            # A. Floor Priority (0 = Same, 1+ = Different)
            obj_floor = obj.get('floor_index', -1)
            is_same_floor = (obj_floor == agent_floor_idx)
            floor_penalty = 0 if is_same_floor else 1
            floor_dist = abs(obj_floor - agent_floor_idx)
            
            # B. Spatial Distance
            obj_pos = np.array(obj['position'])
            dist = math.sqrt((pose['x'] - obj_pos[0])**2 + (pose['z'] - obj_pos[2])**2)
            
            return (floor_penalty, floor_dist, dist)

        potential_candidates.sort(key=priority_sort)
        
        # 5. Save to Class Variable
        self.candidates = potential_candidates
        print(f"🗺️ Search: Found {len(self.candidates)} candidates for '{target_label}'.")

    def _find_best_candidate(self, pose, goal_name):
        """
        Helper: Scans the map for the closest object matching the goal.
        Returns the object dict or None.
        """
        if not self.objects: return None
        
        # 1. Clean Goal
        target_label = goal_name.lower().replace("find the ", "").strip()
        
        # 2. Filter Candidates
        candidates = [obj for obj in self.objects if target_label in obj['label'].lower()]
        
        if not candidates: return None

        # 3. Find Closest
        agent_pos = np.array([pose['x'], pose['y'], pose['z']])
        best_dist = float('inf')
        best_obj = None

        for obj in candidates:
            obj_pos = np.array(obj['position']) 
            # Dist on X/Z plane (Index 0 and 2)
            dist = math.sqrt((agent_pos[0] - obj_pos[0])**2 + (agent_pos[2] - obj_pos[2])**2)
            
            if dist < best_dist:
                best_dist = dist
                best_obj = obj
                
        return best_obj

    def _calculate_nav_metrics(self, pose, target_pos):
        """
        Helper: pure math to calculate distance and bearing to a specific coord.
        """
        agent_pos = np.array([pose['x'], pose['y'], pose['z']])
        
        # 1. Distance (Euclidean X/Z)
        dx = target_pos[0] - agent_pos[0]
        dz = target_pos[2] - agent_pos[2]
        dist = math.sqrt(dx**2 + dz**2)
        
        # 2. Angle
        target_angle_rad = math.atan2(-dx, -dz)
        target_angle_deg = math.degrees(target_angle_rad)
        
        if target_angle_deg < 0: target_angle_deg += 360
        
        # 3. Bearing Diff
        diff = target_angle_deg - pose['heading']
        if diff > 180: diff -= 360
        if diff < -180: diff += 360
        
        return round(dist, 2), round(diff, 1)
    
    def floor_check(self, current_pose, current_target_coords):
        """
        Checks vertical distance to the goal.
        Returns:
            True: If on the correct floor (or climbing stairs).
            False: If on the wrong floor (sets self.locked_subgoal to stairs).
        """
        if current_target_coords is None:
            return True # Default to True if no target to check against

        # 1. Calculate Vertical Difference
        target_y = current_target_coords[1]
        agent_y = current_pose['y']
        vertical_diff = abs(target_y - agent_y)
        
        # 2. Threshold Check (Standard floor height is ~3.0m)
        if vertical_diff > 1.5:
            
            # 3. Find Connector (Stairs/Elevator)
            connector = self._find_best_candidate(current_pose, "stairs")
            
            if connector:
                connector_pos = connector['position']
                dist, bearing = self._calculate_nav_metrics(current_pose, connector_pos)

                if dist > 1.5:
                    print(f"🏢 WRONG FLOOR (Δy={vertical_diff:.1f}m). Locking onto stairs...")
                    self.locked_subgoal = connector
                    return False
                else:
                    print(f"🧗 CLIMBING STAIRS... (Dist: {dist:.1f}m)")
                    return False
            else:
                print(f"⚠️ Wrong floor (Δy={vertical_diff:.1f}m), but NO STAIRS found!")
                return False
            
        # 4. Correct Floor
        return True
    
    def unlock_target(self):
        """Call this when the agent gives up on the current target or wants to re-scan."""
        print("🗺️ Map: 🔓 Target Unlocked/Reset.")
        self.locked_target = None

class GridPlanner:
    def __init__(self, debug_dir):
        self.step_size = 0.25
        self.turn_angle = 15.0
        self.goal_threshold = 0.5 
        self.robot_radius = 0.40 
        
        # Where to save the debug images
        self.debug_dir = debug_dir
        os.makedirs(self.debug_dir, exist_ok=True)
        
        # Clean debug directory
        for f in os.listdir(self.debug_dir):
            os.remove(os.path.join(self.debug_dir, f))
        
        self.frame_count = 0
        self.astar_failed_counter = 0
        
        self.exploration_history = []

    def plan_action(self, current_pose, target_coords, lidar_blocked, map_handler, current_step):
        
        self.frame_count = current_step
        
        rx, ry, rz, h = current_pose['x'], current_pose['y'], current_pose['z'], current_pose['heading']
        tx, tz = target_coords[0], target_coords[2]
        
        # 1. Arrival Check
        dist = math.sqrt((tx - rx)**2 + (tz - rz)**2)
        if dist < self.goal_threshold:
            print(f"🎯 Local Goal Reached ({dist:.2f}m).")
            action = "Goal reached"
            return action

        # 2. Get Floor Grid
        floor_idx = -1
        min_diff = 2.0
        for idx, data in map_handler.floor_grids.items():
            if abs(ry - data['height']) < min_diff:
                min_diff = abs(ry - data['height'])
                floor_idx = idx
        
        if floor_idx == -1:
            print("⚠️ Robot floating! No floor grid found.")
            return "turn_right"

        grid_data = map_handler.floor_grids[floor_idx]
        # Copy grid so we don't permanently draw dynamic obstacles on the global map (optional)
        # For now, modifying the global map is actually GOOD for persistence.
        grid = grid_data['grid'] 
        ox, oz = grid_data['origin_x'], grid_data['origin_z']
        res = grid_data['resolution']

        # 3. Dynamic Obstacle Update
        
        is_blocked = False
        obs_local = None
        
        # Handle the input format safely
        if isinstance(lidar_blocked, tuple) or isinstance(lidar_blocked, list):
            is_blocked = lidar_blocked[0]
            if len(lidar_blocked) > 1:
                obs_local = lidar_blocked[1]
        else:
            is_blocked = lidar_blocked # Fallback if just boolean

        if is_blocked and obs_local:
            lx, lz = obs_local # Local X, Z relative to robot
            
            rad = math.radians(h)
            cos_a, sin_a = math.cos(rad), math.sin(rad)
            
            wx = rx + (-math.sin(rad) * -lz) + (math.cos(rad) * lx)
            wz = rz + (-math.cos(rad) * -lz) + (-math.sin(rad) * lx)
            
            gx, gz = self._world_to_grid(wx, wz, ox, oz, res)
            
            if self._is_valid(gx, gz, grid.shape):
                print(f"✍️ Precise Obstacle Map: Local({lx:.2f}, {lz:.2f}) -> Grid[{gx}, {gz}]")
                # Mark just a small spot (Don't inflate too much or you seal the gap)
                grid[gz, gx] = 1 
                
                # Tiny inflation (Cross shape)
                neighbors = [(0,1), (0,-1), (1,0), (-1,0)]
                for dx, dy in neighbors:
                    if self._is_valid(gx+dx, gz+dy, grid.shape):
                        grid[gz+dy, gx+dx] = 1

        # 4. Run A*
        raw_start_node = self._world_to_grid(rx, rz, ox, oz, res)
        raw_goal_node = self._world_to_grid(tx, tz, ox, oz, res)
        
        real_goal = self._find_nearest_walkable(grid, raw_goal_node)
        real_start = self._find_nearest_walkable(grid, raw_start_node)
        
        if real_start is None or real_goal is None:
            print(f"🚨 Planner Error: Could not find walkable Start ({real_start}) or Goal ({real_goal}) on grid.")
            self.astar_failed_counter += 1
            # Instead of crashing, we force a turn to try and "see" a better path
            return "turn_right"
        
        if not real_goal:
            print("🚨 Critical Map Error: No walkable space found near goal.")
            return "turn_right"
        
        path = self._astar(grid, real_start, real_goal)
        
        # --- 5. VISUALIZATION (New) ---
        self._visualize_path(grid, real_start, real_goal, path, floor_idx)
        # -----------------------------

        if path is None:
            print("🚨 A* Failed! No path found (Blocked or Unreachable).")
            self.astar_failed_counter += 1 
            # If we are close but can't plan, try inching forward blindly or turn
            if dist < 1.0:
                 return "move_forward"
            return "turn_right"

        if len(path) < 2:
            print(f"🎯 Local Goal Reached ({dist:.2f}m).")
            action = "Goal reached"
            return action
        
        # 6. Follow Path
        lookahead = min(6, len(path) - 1)
        target_node = path[lookahead]
        wx, wz = self._grid_to_world(target_node, ox, oz, res)
        
        dx = wx - rx
        dz = wz - rz
        
        target_rad = math.atan2(-dx, -dz) 
        target_deg = math.degrees(target_rad) % 360
        diff = (target_deg - h + 180) % 360 - 180
        
        if abs(diff) > 20:
            return "turn_left" if diff > 0 else "turn_right"
        else:
            return "move_forward"
        
    def _find_nearest_walkable(self, grid, start_node, max_radius_cells=20):
        """
        BFS search to find the closest 0 (empty) cell if start_node is 1 (wall).
        """
        gx, gy = start_node
        rows, cols = grid.shape
        
        # If valid immediately, return it
        if 0 <= gx < cols and 0 <= gy < rows and grid[gy, gx] == 0:
            return (gx, gy)
            
        # BFS Spiral
        visited = set()
        queue = [(gx, gy)]
        visited.add((gx, gy))
        
        while queue:
            cx, cy = queue.pop(0)
            
            # Check if this is floor
            if 0 <= cx < cols and 0 <= cy < rows:
                if grid[cy, cx] == 0:
                    return (cx, cy)
            
            # Stop if too far (1 meter approx)
            if abs(cx - gx) > max_radius_cells or abs(cy - gy) > max_radius_cells:
                continue

            # Add neighbors
            neighbors = [(0,1), (0,-1), (1,0), (-1,0)]
            for dx, dy in neighbors:
                nx, ny = cx + dx, cy + dy
                if (nx, ny) not in visited:
                    visited.add((nx, ny))
                    queue.append((nx, ny))
                    
        return None
    
    def sample_valid_point(self, current_pose, map_handler, exploration_history=None, min_dist=1.5, max_dist=6.0, history_avoid_radius=2.0):
        """
        Stateless sampler. 
        Allow hallways (2 walls), reject corners/dead-ends (3+ walls).
        """
        robot_y = current_pose['y']
        
        # 1. Floor Finding
        floor_idx = -1
        min_diff = 2.0
        for idx, data in map_handler.floor_grids.items():
            if abs(robot_y - data['height']) < min_diff:
                min_diff = abs(robot_y - data['height'])
                floor_idx = idx
        
        if floor_idx == -1: return None

        # 2. Grid Setup
        grid_data = map_handler.floor_grids[floor_idx]
        grid = grid_data['grid']
        ox, oz = grid_data['origin_x'], grid_data['origin_z']
        res = grid_data['resolution']
        rows, cols = grid.shape
        
        best_fallback = None
        best_fallback_score = -1.0 
        
        # Safe handling of history input
        if exploration_history is None: exploration_history = []

        for _ in range(200): 
            rand_gx = random.randint(0, cols-1) 
            rand_gy = random.randint(0, rows-1) 
            
            # --- CHECK 1: Collision ---
            if grid[rand_gy, rand_gx] == 1: continue

            # --- CHECK 2: Relaxed Neighbor Safety (HALLWAY FIX) ---
            walls = 0
            # Check boundaries strictly
            if 0 < rand_gx < cols-1 and 0 < rand_gy < rows-1:
                if grid[rand_gy+1, rand_gx] == 1: walls += 1
                if grid[rand_gy-1, rand_gx] == 1: walls += 1
                if grid[rand_gy, rand_gx+1] == 1: walls += 1
                if grid[rand_gy, rand_gx-1] == 1: walls += 1
            
            # FIX: Only reject if 3 or 4 neighbors are walls (Corners/Dead-ends).
            # 2 walls (Hallways) are now ALLOWED.
            if walls >= 3: continue

            # --- CHECK 3: Distance ---
            wx, wz = self._grid_to_world((rand_gx, rand_gy), ox, oz, res)
            dist_to_robot = math.sqrt((wx - current_pose['x'])**2 + (wz - current_pose['z'])**2)
            
            if not (min_dist < dist_to_robot < max_dist): continue
            
            candidate = [wx, robot_y, wz]

            # --- CHECK 4: History Novelty ---
            # If no history, this is instantly valid
            if not exploration_history:
                return candidate

            min_dist_hist = float('inf')
            for hx, hy, hz in exploration_history:
                d = math.sqrt((wx - hx)**2 + (wz - hz)**2)
                if d < min_dist_hist: min_dist_hist = d
            
            # Best Case: Truly Novel
            if min_dist_hist > history_avoid_radius:
                return candidate
            
            # Fallback: Keep the one furthest from history
            if min_dist_hist > best_fallback_score:
                best_fallback_score = min_dist_hist
                best_fallback = candidate
                    
        if best_fallback:
            print(f"⚠️ Exploration Saturated. Using fallback (Dist {best_fallback_score:.2f}m).")
            return best_fallback

        return None
    
    def sample_navmesh_point(self, sim_instance, current_pose, min_dist=1.5, max_dist=6.0):
        pathfinder = sim_instance.pathfinder
        robot_pos = np.array([current_pose['x'], current_pose['y'], current_pose['z']], dtype=np.float32)
        
        for _ in range(50):
            # This returns a Magnum.Vector3
            point = pathfinder.get_random_navigable_point_near(robot_pos, max_dist)
            
            if point is not None:
                # Convert Magnum.Vector3 to a standard Python list to avoid swizzle errors
                point_list = [point[0], point[1], point[2]]
                
                dist = math.sqrt(
                    (point_list[0] - robot_pos[0])**2 + 
                    (point_list[2] - robot_pos[2])**2
                )
                
                # Distance and floor height check (Y-axis)
                if min_dist < dist < max_dist and abs(point_list[1] - robot_pos[1]) < 0.5:
                    return point_list
                    
        return None

    def _visualize_path(self, grid, start, goal, path, floor_idx):
        """Draws the grid, start/goal, and A* path to an image."""
        
        # 1. Create Base Image (0=Black Wall, 255=White Space)
        # Invert grid: 1(Wall) -> 0(Black), 0(Space) -> 255(White)
        img = ((1 - grid) * 255).astype(np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) # Convert to Color for drawing
        
        # 2. Draw Start (Blue) & Goal (Green)
        # Note: cv2 uses (x, y). Grid is (row, col) -> (y, x).
        # So we pass (start[0], start[1]) which is (x, y) correctly.
        cv2.circle(img, (start[0], start[1]), 3, (255, 0, 0), -1) # Blue
        cv2.circle(img, (goal[0], goal[1]), 3, (0, 255, 0), -1)   # Green
        
        # 3. Draw Path (Red)
        if path:
            # Convert path list [(x,y), (x,y)] to numpy array for polylines
            pts = np.array(path, np.int32)
            pts = pts.reshape((-1, 1, 2))
            cv2.polylines(img, [pts], False, (0, 0, 255), 1)
            
        # 4. Flip for Visualization (Map Origin vs Image Origin)
        img = cv2.flip(img, 0)
        
        # 5. Save
        filename = f"plan_step_{self.frame_count:04d}_floor_{floor_idx}.png"
        save_path = os.path.join(self.debug_dir, filename)
        # cv2.imwrite(save_path, img)

    # ... (Keep _world_to_grid, _grid_to_world, _astar, _heuristic, _is_valid as before) ...
    # ... (Copy them from the previous response) ...
    def _world_to_grid(self, wx, wz, ox, oz, res):
        gx = int((wx - ox) / res)
        gz = int((wz - oz) / res)
        return (gx, gz)

    def _grid_to_world(self, node, ox, oz, res):
        wx = (node[0] * res) + ox + (res/2)
        wz = (node[1] * res) + oz + (res/2)
        return (wx, wz)

    def _is_valid(self, x, y, shape):
        h, w = shape
        return 0 <= x < w and 0 <= y < h

    def _astar(self, grid, start, goal):
        rows, cols = grid.shape
        open_set = []
        heapq.heappush(open_set, (0, start))
        came_from = {}
        g_score = {start: 0}
        f_score = {start: self._heuristic(start, goal)}
        
        while open_set:
            _, current = heapq.heappop(open_set)
            
            if current == goal:
                return self._reconstruct_path(came_from, current)
            
            neighbors = [(0,1), (0,-1), (1,0), (-1,0), (1,1), (1,-1), (-1,1), (-1,-1)]
            
            for dx, dy in neighbors:
                nx, ny = current[0] + dx, current[1] + dy
                
                if 0 <= nx < cols and 0 <= ny < rows:
                    if grid[ny, nx] == 1: continue 
                    
                    dist = 1.414 if dx!=0 and dy!=0 else 1.0
                    tentative_g = g_score[current] + dist
                    
                    if tentative_g < g_score.get((nx, ny), float('inf')):
                        came_from[(nx, ny)] = current
                        g_score[(nx, ny)] = tentative_g
                        f_score[(nx, ny)] = tentative_g + self._heuristic((nx, ny), goal)
                        heapq.heappush(open_set, (f_score[(nx, ny)], (nx, ny)))
                        
        return None

    def _heuristic(self, a, b):
        return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)

    def _reconstruct_path(self, came_from, current):
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return path
    
    def generate_grid_viewpoint(self, target_coords, map_handler, current_pose, radius_list=[0.2, 0.4, 0.6]):
        """
        Generates a reachable standing point (Viewpoint) around the target using ONLY the local Occupancy Grid.
        Includes extensive debugging to diagnose rejection reasons.
        """
        tx, ty, tz = target_coords
        rx, rz = current_pose['x'], current_pose['z']
        
        # print(f"\n🔍 --- VIEWPOINT GENERATION DEBUG ---")
        # print(f"   Target World: ({tx:.2f}, {ty:.2f}, {tz:.2f})")
        
        # 1. Identify the correct floor grid
        floor_idx = -1
        min_diff = 2.0
        for idx, data in map_handler.floor_grids.items():
            if abs(ty - data['height']) < min_diff:
                min_diff = abs(ty - data['height'])
                floor_idx = idx
                
        if floor_idx == -1:
            print("   ⚠️ FAILED: Target is floating/off-floor (No matching grid layer).")
            return None

        # Get Grid Specs
        grid_data = map_handler.floor_grids[floor_idx]
        grid = grid_data['grid']
        ox, oz = grid_data['origin_x'], grid_data['origin_z']
        res = grid_data['resolution']
        rows, cols = grid.shape
        
        # Convert Target to Grid Coords
        target_gx, target_gy = self._world_to_grid(tx, tz, ox, oz, res)
        
        # DEBUG: Check the status of the TARGET cell itself
        target_status = "UNKNOWN"
        if self._is_valid(target_gx, target_gy, (cols, rows)):
            target_status = "OCCUPIED (1)" if grid[target_gy, target_gx] == 1 else "FREE (0)"
        else:
            target_status = "OUT_OF_BOUNDS"
            
        print(f"   Target Grid: [{target_gx}, {target_gy}] | Status: {target_status}")
        
        valid_candidates = []
        
        # Counters for debugging
        total_checked = 0
        fail_bounds = 0
        fail_occupied = 0
        fail_los = 0
        
        # Agent Grid Coords (For scoring calculation only)
        agent_gx, agent_gy = self._world_to_grid(rx, rz, ox, oz, res)
        
        # 2. Sample Rings
        for r in radius_list:
            r_cells = int(r / res)
            
            # Sample points around the circle
            for angle_deg in range(0, 360, 30):
                total_checked += 1
                rad = math.radians(angle_deg)
                
                # Candidate Grid Coords
                cx = int(target_gx + r_cells * math.cos(rad))
                cy = int(target_gy + r_cells * math.sin(rad))
                
                # --- FILTER 1: Bounds ---
                if not self._is_valid(cx, cy, (cols, rows)):
                    fail_bounds += 1
                    continue
                
                # --- FILTER 2: Collision (Is the standing spot inside a wall?) ---
                if grid[cy, cx] == 1: 
                    fail_occupied += 1
                    continue
                    
                # --- FILTER 3: Line of Sight (Smart Raycast) ---
                # tolerance_cells=15 ensures we don't fail just because the target is "thick"
                if not self._has_line_of_sight(grid, (cx, cy), (target_gx, target_gy), tolerance_cells=15):
                    fail_los += 1
                    continue
                    
                # --- SCORING ---
                dist_travel = math.sqrt((cx - agent_gx)**2 + (cy - agent_gy)**2)
                
                # Radius Penalty (Force inner rings)
                radius_cost = r * 5.0 
                
                total_score = dist_travel + radius_cost
                
                # Convert Candidate Grid -> World Meters
                wx, wz = self._grid_to_world((cx, cy), ox, oz, res)

                valid_candidates.append({
                    'coords': [wx, ty, wz],
                    'score': total_score
                })
        
        # --- SUMMARY PRINT ---
        # print(f"   📊 Stats: Total={total_checked} | Bounds_Fail={fail_bounds} | Occupied_Fail={fail_occupied} | LoS_Fail={fail_los}")
        # print(f"   ✅ Valid Candidates Found: {len(valid_candidates)}")
        
        # 3. Pick Best
        if not valid_candidates:
            print("   ⚠️ FAILED: No valid candidates found.")
            
            if fail_occupied > (total_checked * 0.8):
                print("   💡 HINT: Most candidates are 'Occupied'. The object might be huge or embedded in walls. Try increasing 'radius_list'.")
            if fail_los > (total_checked * 0.8):
                 print("   💡 HINT: LoS Failing. The target center might be deep inside the obstacle, blocking the ray.")
            
            # print("---------------------------------------")
            return None
            
        # Sort by distance to agent (ascending)
        valid_candidates.sort(key=lambda x: x['score'])
        
        best = valid_candidates[0]['coords']
        # print(f"   🏆 Selected Best: {best}")
        # print("---------------------------------------")
        
        return best

    def _has_line_of_sight(self, grid, start_node, end_node, tolerance_cells=15):
        """
        Smart Raycast.
        Returns TRUE if:
        1. The path is completely clear.
        2. OR the path hits an obstacle, but that obstacle is close enough to the target 
           (implying we are looking AT the target object, not a wall in between).
        """
        x0, y0 = start_node
        x1, y1 = end_node
        
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        x, y = x0, y0
        
        sx = -1 if x0 > x1 else 1
        sy = -1 if y0 > y1 else 1
        
        err = dx - dy
        
        while True:
            # Check if current cell is occupied
            if grid[y, x] == 1:
                # WE HIT SOMETHING!
                # Now check: Is this the target object, or a wall in between?
                
                # Calculate distance from this hit-point to the goal
                dist_to_goal = math.sqrt((x - x1)**2 + (y - y1)**2)
                
                # If we are within ~15 cells (approx 0.75m at 0.05 res) of the center,
                # we assume we have successfully "seen" the object surface.
                if dist_to_goal < tolerance_cells:
                    return True # SUCCESS: We see the object surface
                else:
                    return False # FAIL: We hit a wall far away from the object
            
            # If we reached the end node without hitting anything (rare for inside-object targets)
            if x == x1 and y == y1:
                return True
                
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x += sx
            if e2 < dx:
                err += dx
                y += sy

# 2. POSE HELPERS
def get_current_pose(sim):
    pos = sim.get_agent(0).state.position
    rot = sim.get_agent(0).state.rotation
    heading = R.from_quat([rot.x, rot.y, rot.z, rot.w]).as_euler('yxz', degrees=True)[0] % 360
    return {"x": round(pos[0], 2), "y": round(pos[1], 2), "z": round(pos[2], 2), "heading": heading}

# 3. PROJECTION & ASSOCIATION ENGINE
def get_camera_matrix(width, height, fov_deg):
    fov_rad = np.deg2rad(fov_deg)
    f = (width / 2) / np.tan(fov_rad / 2)
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]])

def parse_json_output(text):
    try:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match: return json.loads(match.group(0))
        return {}
    except: return {}
    
def create_general_perception_prompt():
    return (
        "You are a visual perception system for a robot.\n"
        "Your task is ONLY to analyze the image.\n\n"

        "Instructions:\n"
        "- Identify ONLY objects that are clearly visible.\n"
        "- Do NOT guess or infer hidden objects.\n"
        "- Report only objects that are clearly visible AND relevant to navigation or interaction.\n"
        "- Ignore background textures and surfaces unless they block movement.\n"
        "- If none are clearly visible, return an empty list.\n\n"

        "Output STRICTLY valid JSON. No extra text.\n"
        "{\n"
        '  "objects": [\n'
        '    {\n'
        '      "label": "<object_category>",\n'
        '      "confidence": "low" | "medium" | "high"\n'
        '    }\n'
        '  ],\n'
        '  "confidence": "low" | "medium" | "high"\n'
        "}"
    )

def create_target_perception_prompt(goal: str):
    return (
        "You are a visual perception system for a robot.\n"
        "Your task is ONLY to analyze the image.\n"
        "The target object may or may not be present.\n\n"

        f"GOAL: {goal}\n\n"

        "Instructions:\n"
        "1. Identify the target object category.\n"
        "2. SCAN the image for this object.\n"
        "3. Explain your reasoning: Describe where the object is.\n"
        "4. Only THEN provide the bounding box.\n\n"

        "Bounding box format:\n"
        "- [ymin, xmin, ymax, xmax]\n"
        "- 0-1000 scale (normalized).\n\n"

        "Output STRICTLY valid JSON:\n"
        "{\n"
        '  "goal_visible": true | false,\n'
        '  "reason": "Describe position and appearance here first...",\n'
        '  "confidence": "low" | "medium" | "high",\n'
        '  "bbox": [ymin, xmin, ymax, xmax] | null\n'
        "}"
    )
    
def create_visual_confirmation_prompt(goal):
    return (
        "You are a visual verification module for a robot.\n\n"

        "TASK:\n"
        "Verify whether the TARGET OBJECT is visible in the image RIGHT NOW.\n"
        "Verify wether the object is far away or close enough to interact with.\n"
        "Do not list all objects. Do not describe the whole scene.\n\n"

        f"TARGET OBJECT: {goal}\n\n"

        "RULES:\n"
        "- Be strict. If you are not sure, set goal_visible to false.\n"
        "- Only mark ONE instance: the most prominent / closest-looking instance.\n"
        "- If the target is not close, set goal_visible to false.\n"
        "- If goal_visible is false, bbox must be null.\n"
        "- bbox format: [ymin, xmin, ymax, xmax] in integer pixel coordinates.\n"
        "- Image origin is top-left.\n"
        "- Confidence must be one of: low, medium, high.\n"
        "- Return ONLY valid JSON. No extra text.\n\n"

        "OUTPUT JSON\n"
        "{\n"
        "  \"goal_visible\": true | false,\n"
        "  \"confidence\": \"low\" | \"medium\" | \"high\",\n"
        "  \"bbox\": [ymin, xmin, ymax, xmax] | null,\n"
        "  \"reason\": \"short reason (max 15 words)\"\n"
        "}"
    )

def create_high_level_reasoning_prompt(context_json):
    return (
        "You are the decision module of a navigation robot. Choose exactly ONE next_state.\n"
        f"MISSION: {context_json.get('goal', 'Unknown')}\n\n"

        "SENSOR_REPORT_JSON:\n"
        f"{json.dumps(context_json, indent=2)}\n\n"
        
        f"⚠️ PREVIOUS EVENT: {context_json.get('last_event', 'None')}\n"
        "Analyze this event. If a strategy failed react accordingly \n\n"
        
        # vision_dist = context_json.get("vision", {}).get("distance", 99.9)
        # map_dist = context_json.get("map", {}).get("distance", 99.9)
        
        f"📏 VISION TARGET DISTANCE: {context_json.get('vision', {}).get('distance', 99.9):.2f} meters\n"
        f"📏 MAP TARGET DISTANCE: {context_json.get('map', {}).get('distance', 99.9):.2f} meters\n"
        "Analyze the distances carefully. You cannot confirm if you are far away.\n\n"

        "STATES MEANING\n\n"

        "VISION_TRACKING:\n"
        "Use this state when the target object is visible with good confidence.\n"
        "The robot moves directly based on visual observations.\n"
        "This state assumes the target is still some distance away.\n"

        "MAP_TRACKING:\n"
        "Use this state when the target is not reliably visible, but a map-based goal position or path exists.\n"
        "The robot follows a planned path using the map.\n"
        "This state should not be used if map planning recently failed.\n"
        
        "VISION_EXPLORATION:\n"
        "Use this state when neither vision nor the map provides a reliable target.\n"
        "The robot explores the environment to find the object.\n\n"
        
        "Read the state explanations carefully before choosing.\n\n"
        
        "DECISION INSTRUCTIONS:\n"
        "Based on the SENSOR_REPORT_JSON, PREVIOUS EVENT, the two distances and the MISSION, choose the best next_state.\n"
        "The best next_state should maximize the chance of reaching the goal efficiently.\n"
        "Make sure to consider recent failures and current visibility.\n"
        "Provide a clear reason for your choice and why your choice makes the most sense as the next step.\n"
        "Explain how the specific fields influenced your decision.\n"
        "Explain why other states were not chosen with reasoning.\n"
        "Justify your choice briefly in the reason field.\n\n"

        "OUTPUT FORMAT:\n"
        "Return STRICT JSON with exactly two keys: next_state, reason.\n"
        "Allowed next_state values: VISION_TRACKING, MAP_TRACKING, VISION_EXPLORATION.\n"
        "reason: one short sentence referencing specific fields.\n"
    )
    
def create_exploration_strategy_prompt(goal, room_data):
    """
    Ranks rooms and decides if the mission is feasible.
    """
    return (
        "You are the high-level strategic planner for a navigation robot.\n"
        "Your task is to prioritize room clusters and decide if the search should continue.\n\n"

        f"MISSION GOAL: {goal}\n\n"

        "ENVIRONMENT DATA (Heuristic Clusters & Seen Objects):\n"
        f"{json.dumps(room_data, indent=2)}\n\n"

        "INSTRUCTIONS:\n"
        "1. Rank ONLY the 'unvisited' clusters by likelihood of containing the goal (0.0 to 1.0).\n"
        "2. TERMINATION: If all semantically plausible rooms have been visited and the goal was not found, set 'terminate' to true.\n\n"

        "Output STRICTLY valid JSON:\n"
        "{\n"
        '  "rankings": [\n'
        '    {\n'
        '      "cluster_id": "<room_id>",\n'
        '      "score": <float>,\n'
        '      "reason": "<short_explanation>"\n'
        '    }\n'
        '  ],\n'
        '  "terminate": true | false,\n'
        '  "decision_summary": "<reason_for_continuing_or_stopping>"\n'
        "}"
    )

    
def visualize_alignment(sim, rgb_image_path, pcd_points, output_path):
    """Projects global PCD and Navigation Path onto camera view."""
    if pcd_points is None: return
    
    rgb_image = cv2.imread(rgb_image_path)

    agent = sim.get_agent(0)
    
    sensor_uuid = "rgb_sensor"
    if sensor_uuid not in agent._sensors:
        for s in agent._sensors:
            if "rgb" in s.lower(): sensor_uuid = s; break
    sensor = agent._sensors[sensor_uuid]
    
    trans_matrix = np.array(sensor.node.absolute_transformation())
    cam_pos = trans_matrix[0:3, 3]
    cam_rot_mat = trans_matrix[0:3, 0:3]
    R_w2c = cam_rot_mat.T
    t_w2c = -R_w2c @ cam_pos
    
    h, w, _ = rgb_image.shape
    hfov = 90.0; focal = (w / 2.0) / np.tan(np.deg2rad(hfov / 2.0)); cx, cy = w / 2.0, h / 2.0
    
    vis = rgb_image.copy()
    if vis.max() <= 1.0: vis = (vis * 255).astype(np.uint8)
    vis = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)

    # 1. Project LiDAR Points (Subsampled)
    pts = pcd_points[::10]
    dists = np.linalg.norm(pts - cam_pos, axis=1)
    pts = pts[dists < 5.0] 
    
    if len(pts) > 0:
        pts_cam = (R_w2c @ pts.T).T + t_w2c
        pts_cam = pts_cam[pts_cam[:, 2] < -0.1]
        
        if len(pts_cam) > 0:
            u = (pts_cam[:, 0] / -pts_cam[:, 2]) * focal + cx
            v = (pts_cam[:, 1] / -pts_cam[:, 2]) * focal + cy
            for i in range(len(u)):
                ui, vi = int(u[i]), int(v[i])
                if 0 <= ui < w and 0 <= vi < h:
                    cv2.circle(vis, (ui, vi), 1, (0, 0, 255), -1) 

    # cv2.imwrite(os.path.join(output_path, "debug_alignment.png"), vis)
    # print(f"📸 Alignment Debug Saved: {output_path}")

def scale_bounding_box(bbox, img_width, img_height):
    """
    Scales bounding box from 0-1000 normalized to pixel coordinates.
    Args:
        bbox: List [ymin, xmin, ymax, xmax] in 0-1000 scale.
        img_width: Width of the image in pixels.
        img_height: Height of the image in pixels.
    Returns:
        Scaled bbox: [ymin, xmin, ymax, xmax] in pixel coordinates.
    """

    if bbox is None or len(bbox) != 4:
        return None

    xmin, ymin, xmax, ymax = map(int, bbox)

    scale_x = img_width / 1000.0
    scale_y = img_height / 1000.0

    ymin = int(ymin * scale_y)
    xmin = int(xmin * scale_x)
    ymax = int(ymax * scale_y)
    xmax = int(xmax * scale_x)

    # 4. Return in the same order as input [ymin, xmin, ymax, xmax]
    return [ymin, xmin, ymax, xmax]

def draw_boundingbox(rgb_image_path, bbox, save_path="debug_found_object.png"):
    """
    Draws a bounding box on the image and saves it.
    Args:
        rgb_image: Numpy array (Height, Width, 3) in RGB format.
        bbox: List [ymin, xmin, ymax, xmax] or None.
    """
    if bbox is None or len(bbox) != 4:
        # print("⚠️ No bounding box to draw. Variable 'bbox: ", bbox)
        return

    rgb_image = cv2.imread(rgb_image_path)

    # Create a copy to avoid modifying the original observation
    vis = rgb_image.copy()
    
    img_h, img_w = vis.shape[:2]
    

    # Convert RGB to BGR for OpenCV handling
    if vis.max() <= 1.0: vis = (vis * 255).astype(np.uint8)
    vis_bgr = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
    
    y_min, x_min, y_max, x_max = scale_bounding_box(bbox, img_w, img_h)
    
    # 4. Clamp coordinates to be inside image (Safety)
    y_min, y_max = max(0, y_min), min(img_h - 1, y_max)
    x_min, x_max = max(0, x_min), min(img_w - 1, x_max)

    # Draw Rectangle: (Image, Start(x,y), End(x,y), Color(B,G,R), Thickness)
    # Red box, thickness 5
    cv2.rectangle(vis_bgr, (x_min, y_min), (x_max, y_max), (0, 0, 255), 5)

    cv2.putText(vis_bgr, "TARGET", (x_min, y_min - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)

    # Save to disk
    # cv2.imwrite(save_path, vis_bgr)
    print(f"📸 Saved detection debug: {save_path}")
    
def create_video_from_hud(image_folder, output_video_path, fps=5):
    """
    Stitches images into video. 
    Auto-converts to playable MP4 using system ffmpeg if OpenCV fails.
    """
    
    # --- 1. Safety Checks ---
    # If output is a directory (or has no extension), automatically append 'replay.mp4'
    if os.path.isdir(output_video_path) or not os.path.splitext(output_video_path)[1]:
        output_video_path = os.path.join(output_video_path, "replay.mp4")
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_video_path), exist_ok=True)

    # --- 2. Gather Images ---
    images = glob.glob(os.path.join(image_folder, "*.png"))
    if not images:
        print(f"❌ No images found in: {image_folder}")
        return

    # Sort numerically (step_1, step_2...)
    try:
        images.sort(key=lambda x: int(re.search(r'step_(\d+)', x).group(1)))
    except AttributeError:
        print("⚠️ Warning: Filename sort failed. Using default.")
        images.sort()

    print(f"🔎 Found {len(images)} frames. Processing...")

    # --- 3. Setup Video Writer ---
    first_frame = cv2.imread(images[0])
    height, width, _ = first_frame.shape
    
    # We will track if we need to convert later
    temp_avi_path = output_video_path.replace(".mp4", "_temp.avi")
    use_fallback = False

    # Try standard MP4 (H.264) first
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    video = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    # If initialization failed, switch to robust MJPG (.avi) fallback
    if not video.isOpened():
        print(f"⚠️ Internal H.264 encoder missing. Switching to AVI fallback + Auto-Convert.")
        video.release()
        use_fallback = True
        fourcc = cv2.VideoWriter_fourcc(*'MJPG')
        video = cv2.VideoWriter(temp_avi_path, fourcc, fps, (width, height))

    # --- 4. Write Frames ---
    for img_path in images:
        img = cv2.imread(img_path)
        if img is None: continue
        
        # Resize safety check
        if img.shape[:2] != (height, width):
            img = cv2.resize(img, (width, height))
        video.write(img)

    video.release()

    # --- 5. Auto-Convert if Fallback was used ---
    if use_fallback:
        print("⚙️ Converting AVI to VSCode-friendly MP4...")
        try:
            # Run ffmpeg command line from Python
            # -y overwrites output, -v error silences logs
            # -pix_fmt yuv420p is VITAL for playing in VS Code/Browsers
            cmd = [
                'ffmpeg', '-y', '-v', 'error',
                '-i', temp_avi_path,
                '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                output_video_path
            ]
            subprocess.run(cmd, check=True)
            
            # Clean up temp file
            if os.path.exists(temp_avi_path):
                os.remove(temp_avi_path)
            print(f"✅ Conversion complete. Saved to: {output_video_path}")
            
        except (subprocess.CalledProcessError, FileNotFoundError):
            print(f"❌ FFmpeg conversion failed. Keeping the AVI file: {temp_avi_path}")
    else:
        print(f"✅ Video saved successfully: {output_video_path}")