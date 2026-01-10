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


# 1. LOGGER
class DebugLogger:
    def __init__(self, debug_root):
        print(f"📝 Initializing Debug Logger at {debug_root}")
        self.root = os.path.join(debug_root, "debug_logs")
        self.step_count = 0
        self.log_file_path = os.path.join(self.root, "all_logs.txt")
        if os.path.exists(self.root): shutil.rmtree(self.root)
        os.makedirs(self.root, exist_ok=True)
        with open(self.log_file_path, "w") as f: f.write("=== VLN LOG ===\n\n")

    def log_perception(self, target_perception_prompt, target_perception_answer_raw, target_perception_answer_json, general_perception_prompt, general_perception_answer_raw, rgb_image_path, currentTrackList):
        # print(f"📝 Logging Perception Step {self.step_count + 1}")
        self.step_count += 1
        step_dir = os.path.join(self.root, f"Step_{self.step_count:03d}")
        os.makedirs(step_dir, exist_ok=True)
        
        if os.path.exists(rgb_image_path): 
            shutil.copy(rgb_image_path, os.path.join(step_dir, "view.png"))
        if os.path.exists("debug_lidar.png"): 
            shutil.copy("debug_lidar.png", os.path.join(step_dir, "lidar_collision_check.png"))
            
        with open(os.path.join(step_dir, "target_perception_prompt.txt"), "w") as f: f.write(target_perception_prompt)
        with open(os.path.join(step_dir, "target_perception_response.txt"), "w") as f: f.write(target_perception_answer_raw)
        with open(os.path.join(step_dir, "general_perception_prompt.txt"), "w") as f: f.write(general_perception_prompt)
        with open(os.path.join(step_dir, "general_perception_response.txt"), "w") as f: f.write(general_perception_answer_raw)

        draw_boundingbox(rgb_image_path, target_perception_answer_json.get("bbox", []), save_path=os.path.join(step_dir, "perception_overlay.png"))
        
        # 4. Save Tracker State (.txt)
        track_file_path = os.path.join(step_dir, "tracker_state.txt")
        with open(track_file_path, "w") as f:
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

    def log_step(self, image_path, prompt_text, response_text, action):
        # print(f"📝 Logging Decision Step {self.step_count + 1}")
        self.step_count += 1
        step_dir = os.path.join(self.root, f"Step_{self.step_count:03d}")
        os.makedirs(step_dir, exist_ok=True)
        
        # if os.path.exists(image_path): 
        #     shutil.copy(image_path, os.path.join(step_dir, "view.png"))
        # if os.path.exists("debug_lidar.png"): 
        #     shutil.copy("debug_lidar.png", os.path.join(step_dir, "lidar_collision_check.png"))
        # if os.path.exists("debug_alignment.png"): 
            # shutil.copy("debug_alignment.png", os.path.join(step_dir, "lidar_projection.png"))
        # if os.path.exists("current_detection.png"):
        #     shutil.copy("current_detection.png", os.path.join(step_dir, "detection.png"))
        #     try: os.remove("current_detection.png") 
        #     except: pass
        # if os.path.exists("debug_candidate_match.png"):
        #     shutil.copy("debug_candidate_match.png", os.path.join(step_dir, "candidate_match.png"))
        #     try: os.remove("debug_candidate_match.png")
        #     except: pass
        
        with open(os.path.join(step_dir, "prompt.txt"), "w") as f: f.write(prompt_text)
        with open(os.path.join(step_dir, "response.txt"), "w") as f: f.write(response_text)
        
        with open(self.log_file_path, "a") as f:
            f.write(f"STEP {self.step_count:03d} | {action.upper()}\n")
            f.write(f"--- PROMPT ---\n{prompt_text}\n--- RESPONSE ---\n{response_text}\n\n")

# 4. DUALMAP HANDLER
class DualMapHandler:
    def __init__(self, dualmap_root=""):
        self.current_scene_id = None
        self.pcd_tree = None
        self.pcd_points = None
        
        self.objects = []
        self.floor_coordinates = [] 
        
        self.last_search_goal = None
        self.candidates = []
        self.checked_candidates = []
        
        self.locked_target = None 
        self.lock_age = 0        
        self.root = dualmap_root
        
        self.live_map = None
        
        self.is_map_loaded = False

    def load_map(self, scene_id):
        if self.current_scene_id != scene_id:
            self.objects = []
            self.floor_coordinates = [] 
            self.candidates = []
            self.checked_candidates = []
            self.locked_target = None
            self.lock_age = 0

            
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
            print(f"📦 Objects Loaded: {len(self.objects)}.")
        
        self.current_scene_id = scene_id

    def check_pcd_collision(self, pose):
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
        in_x = (x_local > -0.35) & (x_local < 0.35)
        in_box = in_z & in_x
        hits = np.sum(in_box)
        
        plt.figure(figsize=(4, 4))
        plt.scatter(x_local, -z_local, s=1, c='gray', alpha=0.5)
        if hits > 0: plt.scatter(x_local[in_box], -z_local[in_box], s=10, c='red')
        plt.arrow(0, 0, 0, 0.2, head_width=0.05, fc='blue')
        plt.plot([-0.2, 0.2, 0.2, -0.2, -0.2], [0.6, 0.6, -0.1, -0.1, 0.6], 'g--')
        plt.title(f"LiDAR: {hits}")
        plt.savefig("debug_lidar.png")
        plt.close()

        if hits > 5: return True, f"BLOCKED ({hits} pts)"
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

    def update_live_map(self, best_track, depth_image_path, pose, object_label):
        """
        Projects a 2D bounding box into 3D world coordinates and updates the live map.
        
        Args:
            best_track (dict): {'bbox': [ymin, xmin, ymax, xmax], 'score': float}
            depth_image_path (str): Path to the current depth image.
            pose (dict): {'x', 'y', 'z', 'heading'} (Agent's current pose)
            object_label (str): The name/category of the object found.
        """

        if self.live_map is None:
            self.live_map = [] # Initialize if empty

        # 1. Load Depth Image
        if not os.path.exists(depth_image_path):
            print(f"⚠️ LiveMap Update Failed: Depth image not found at {depth_image_path}")
            return

        # Habitat depth is usually float32 or uint16. 
        # Assuming standard Habitat encoding (distance in meters).
        depth_img = np.load(depth_image_path)
        
        if depth_img is None:
            return

        # 2. Get Center of Bounding Box
        bbox = best_track['bbox'] # [ymin, xmin, ymax, xmax]
        cy = int((bbox[0] + bbox[2]) / 2)
        cx = int((bbox[1] + bbox[3]) / 2)
        
        # Clamp to image bounds
        h, w = depth_img.shape[:2]
        cy = max(0, min(cy, h - 1))
        cx = max(0, min(cx, w - 1))

        # 3. Sample Depth at Center
        # Note: Habitat depth usually needs scaling. If using PNG sensor output, 
        # it might be scaled by 1000 or 5000. 
        # Standard Habitat Sim usually returns raw floats if accessed directly, 
        # but loaded from disk often requires a scale factor. 
        # Adjust 'depth_scale' based on your sensor config!
        depth_val = depth_img[cy, cx]
        
        # Heuristic: If depth is 0 (invalid), try a small kernel around center
        if depth_val == 0:
            roi = depth_img[max(0, cy-2):min(h, cy+3), max(0, cx-2):min(w, cx+3)]
            depth_val = np.max(roi) # Use max depth in kernel (safest for occlusion)
            
        if depth_val <= 0.1 or depth_val > 10.0: # Ignore noise or too far
            print(f"⚠️ LiveMap: Ignored object '{object_label}' (Invalid Depth: {depth_val})")
            return

        # 4. Project Pixel to 3D Camera Coordinates
        # Standard Pinhole Camera Model
        # FOV is typically 90 degrees for Habitat
        H_FOV = 90.0
        fx = (w / 2.0) / math.tan(math.radians(H_FOV / 2.0))
        
        # X (Right), Y (Up), Z (Forward/Depth) relative to camera
        # Note: In Habitat camera frame, -Z is forward, Y is Up, X is Right.
        local_z = -depth_val  # Forward is negative Z
        local_x = (cx - (w / 2.0)) * (depth_val / fx)
        local_y = (cy - (h / 2.0)) * (depth_val / fx) # You might ignore height for 2D maps
        
        # 5. Transform Camera -> World
        # Habitat World: Y is Up. Agent Heading 0 is -Z.
        # We need to rotate the local point by the agent's heading.
        
        heading_rad = math.radians(pose['heading'])
        cos_h = math.cos(heading_rad)
        sin_h = math.sin(heading_rad)
        
        # Rotate local (x, z) by heading
        # World X = Local X * cos - Local Z * sin
        # World Z = Local X * sin + Local Z * cos
        # (Standard 2D rotation matrix)
        world_x = pose['x'] + (local_x * cos_h - local_z * sin_h)
        world_z = pose['z'] + (local_x * sin_h + local_z * cos_h)
        
        # 6. Update Live Map
        new_object = {
            "id": len(self.live_map) + 1,
            "label": object_label,
            "position": [world_x, pose['y'], world_z], # Store simple 3D coord
            "confidence": best_track.get('score', 0.5),
            "seen_at_pose": pose
        }
        
        # Simple duplicate check (if an object of same label is < 0.5m away, update it)
        is_duplicate = False
        for obj in self.live_map:
            dist = math.sqrt((obj['position'][0] - world_x)**2 + (obj['position'][2] - world_z)**2)
            if dist < 0.5 and obj['label'] == object_label:
                # Update position (average)
                obj['position'][0] = (obj['position'][0] + world_x) / 2
                obj['position'][2] = (obj['position'][2] + world_z) / 2
                obj['confidence'] = max(obj['confidence'], new_object['confidence'])
                is_duplicate = True
                print(f"🗺️ LiveMap: Updated existing '{object_label}' at {obj['position']}")
                break
        
        if not is_duplicate:
            self.live_map.append(new_object)
            print(f"🗺️ LiveMap: Added NEW '{object_label}' at [{world_x:.2f}, {world_z:.2f}]")
        

class LocalPlanner:
    def __init__(self):
        self.step_size = 0.25
        self.turn_angle = 30.0
        self.align_threshold = 20.0
        self.goal_threshold = 0.50
        self.centroid_dist = 1.25
        
        self.stuck_count = 0
        self.recovery_steps = 0
        self.history = [] 
        self.last_evasive_turn = "turn_right" 

    def plan_action(self, current_pose, target_coords, lidar_blocked=False):
        rx, rz = current_pose['x'], current_pose['z']
        tx, tz = target_coords[0], target_coords[2]
        dx, dz = tx - rx, tz - rz
        dist = math.sqrt(dx**2 + dz**2)

        # 1. Arrival Checks
        if dist < self.goal_threshold:
            print(f"🎯 Local Goal Reached ({dist:.2f}m).")
            return "stop"
        if dist < self.centroid_dist and lidar_blocked:
            print(f"🛑 Blocked near goal ({dist:.2f}m). Assuming arrival.")
            return "stop"

        # 2. Persistence (The "Blind Drive")
        if self.recovery_steps > 0:
            if not lidar_blocked:
                self.recovery_steps -= 1
                # CRITICAL: Do not calculate heading here. Just drive.
                print(f"🛡️ PERSISTENCE: Clearing obstacle... ({self.recovery_steps} left)")
                return "move_forward"
            else:
                # We hit the wall WHILE trying to escape.
                # Increase panic: Spin again in the same direction.
                print(f"🛡️ PERSISTENCE: Blocked during escape! Spinning {self.last_evasive_turn.upper()}...")
                return self.last_evasive_turn

        # 3. Heading Logic
        target_rad = math.atan2(-dx, -dz) 
        target_deg = math.degrees(target_rad)
        if target_deg < 0: target_deg += 360
        
        current_deg = current_pose['heading']
        diff = target_deg - current_deg
        if diff > 180: diff -= 360
        if diff < -180: diff += 360

        # 4. Oscillation Check
        self._update_history(rx, rz)
        if self._check_stuck():
            print("😵 OSCILLATION: Major stuck detected.")
            self.history = []
            
            # ESCALATION 1: Force a LONG blind drive (1.5 meters)
            self.recovery_steps = 6 
            self.last_evasive_turn = "turn_right" if random.random() > 0.5 else "turn_left"
            return self.last_evasive_turn

        # 5. Collision Logic (The Smart Part)
        if lidar_blocked:
            self.stuck_count += 1
            print(f"🛡️ BLOCKED ({self.stuck_count}). Evasive Turn.")
            
            # ESCALATION 2: If we keep hitting things, drive further away.
            # 1st Hit: 3 steps (0.75m)
            # 2nd+ Hit: 6 steps (1.50m) -> Forces it to really leave the area
            if self.stuck_count > 1:
                self.recovery_steps = 6
            else:
                self.recovery_steps = 3
            
            # Bias the turn away from the goal
            if diff > 0: self.last_evasive_turn = "turn_right" 
            else: self.last_evasive_turn = "turn_left"
                
            return self.last_evasive_turn

        else:
            # If we are free, slowly reset the stuck count (decay it)
            # This remembers "I was just stuck" for a few frames
            self.stuck_count = max(0, self.stuck_count - 1)
            
            if diff > self.align_threshold: return "turn_left"
            elif diff < -self.align_threshold: return "turn_right"
            return "move_forward"

    def _update_history(self, x, z):
        self.history.append((x, z))
        if len(self.history) > 10: self.history.pop(0)

    def _check_stuck(self):
        if len(self.history) < 10: return False
        start, curr = np.array(self.history[0]), np.array(self.history[-1])
        return np.linalg.norm(start - curr) < 0.25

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
    

def create_decision_prompt(goal, pose, map_hint, perception_json, allowed_actions, history_summary, stuck_count, oscillation_score, lock_age, mode="MAP_GUIDED"):
    return (
        f"GOAL: {goal}\nPOSE: {pose}\nMODE: {mode}\nMAP HINT: {map_hint}\n"
        f"PERCEPTION: {json.dumps(perception_json)}\n"
        f"HISTORY: {history_summary}\nSTUCK COUNT: {stuck_count}\n"
        f"OSCILLATION SCORE: {oscillation_score} (Detected repetitive actions)\n"
        f"LOCK AGE: {lock_age} steps (How long we chased this target)\n\n"
        f"ALLOWED ACTIONS: {allowed_actions}\n"
        "INSTRUCTION: Choose best action from ALLOWED ACTIONS.\n"
        "Output strictly JSON:\n"
        "{\n"
        '  "action": "one_of_allowed_actions",\n'
        '  "reason": "short explanation"\n'
        "}"
    )
    
def create_visual_confirmation_prompt(goal):
    return (
        "You are a visual verification module for a robot.\n\n"

        "TASK:\n"
        "Verify whether the TARGET OBJECT is visible in the image RIGHT NOW.\n"
        "Do not list all objects. Do not describe the whole scene.\n\n"

        f"TARGET OBJECT: {goal}\n\n"

        "RULES:\n"
        "- Be strict. If you are not sure, set goal_visible to false.\n"
        "- Only mark ONE instance: the most prominent / closest-looking instance.\n"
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

    cv2.imwrite(os.path.join(output_path, "debug_alignment.png"), vis)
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
    cv2.imwrite(save_path, vis_bgr)
    print(f"📸 Saved detection debug: {save_path}")