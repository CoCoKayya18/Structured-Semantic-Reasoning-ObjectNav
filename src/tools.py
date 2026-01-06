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


# 1. LOGGER
class DebugLogger:
    def __init__(self, debug_root):
        print(f"📝 Initializing Debug Logger at {debug_root}")
        self.root = debug_root
        self.step_count = 0
        self.log_file_path = os.path.join(self.root, "all_logs.txt")
        if os.path.exists(self.root): shutil.rmtree(self.root)
        os.makedirs(self.root, exist_ok=True)
        with open(self.log_file_path, "w") as f: f.write("=== VLN LOG ===\n\n")

    def log_perception(self, prompt, response_raw, response_json, rgb_image_path, currentTrackList):
        # print(f"📝 Logging Perception Step {self.step_count + 1}")
        self.step_count += 1
        step_dir = os.path.join(self.root, f"Step_{self.step_count:03d}")
        os.makedirs(step_dir, exist_ok=True)
        
        if os.path.exists(rgb_image_path): 
            shutil.copy(rgb_image_path, os.path.join(step_dir, "view.png"))
        if os.path.exists("debug_lidar.png"): 
            shutil.copy("debug_lidar.png", os.path.join(step_dir, "lidar_collision_check.png"))
            
        with open(os.path.join(step_dir, "perception_prompt.txt"), "w") as f: f.write(prompt)
        with open(os.path.join(step_dir, "perception_response.txt"), "w") as f: f.write(response_raw)
        
        draw_boundingbox(rgb_image_path, response_json.get("bbox", []), save_path=os.path.join(step_dir, "perception_overlay.png"))
        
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
    def __init__(self):
        self.current_scene_id = None
        self.pcd_tree = None
        self.pcd_points = None
        self.objects = []
        self.floors_meta = [] 
        self.loaded_grids = {}
        self.candidates = []
        self.locked_target = None 
        self.lock_age = 0        
        self.goal_in_map = True
        self.locked_goal_name = None
        self.current_cand_idx = 0
        self.current_path = []    
        self.potential_lock_target = None
        self.lock_confirm_counter = 0
        self.is_map_loaded = None

    def init_config(self, dualmap_root, layout_path_override=None):
        self.root = dualmap_root
        self.layout_path = layout_path_override

    def load_map(self, scene_id):
        if self.current_scene_id != scene_id:
            self.locked_target = None
            self.lock_age = 0
            self.candidates = []
            self.locked_goal_name = None
            self.current_path = []
            self.potential_lock_target = None
            self.lock_confirm_counter = 0
            
        if self.current_scene_id == scene_id: return
        
        # 1. Define Rotation Matrix ONCE
        rotation_fix = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
        print(f"🗺️  Loading Map from {self.root}")

        # 2. Load and Rotate Point Cloud
        pcd_path = self.layout_path if self.layout_path else os.path.join(self.root, scene_id, "layout.pcd")
        if os.path.exists(pcd_path):
            try:
                pcd = o3d.io.read_point_cloud(pcd_path)
                pts = np.asarray(pcd.points)
                
                # Apply rotation
                pts = pts @ rotation_fix.T 
                
                self.pcd_points = pts
                self.pcd_tree = KDTree(pts)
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
            
            self.objects = []
            for obj in raw_objects:
                raw_pos = np.array(obj['position']) # [x, y, z]
                
                # APPLY SAME ROTATION MATRIX
                # We treat raw_pos as a vector and multiply
                fixed_pos = raw_pos @ rotation_fix.T
                
                # Convert back to list if needed, or keep as numpy
                obj['position'] = fixed_pos.tolist()
                
                # Fix the 'category' vs 'label' issue here while we are at it
                if 'label' in obj and 'category' not in obj:
                    obj['category'] = obj['label']
                
                self.objects.append(obj)
            print(f"📦 Objects Loaded: {len(self.objects)}.")
        
        # 4. Load Metadata
        meta_path = os.path.join(self.root, scene_id, "agent_map", "grid_meta.json")
        if os.path.exists(meta_path):
            with open(meta_path) as f: 
                self.floors_meta = json.load(f)["floors"]
                self.floors_meta.sort(key=lambda x: x['floor_y'])
        
        self.current_scene_id = scene_id
        self.loaded_grids = {}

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
        
        in_z = (z_local > -0.60) & (z_local < 0.10)
        in_x = (x_local > -0.20) & (x_local < 0.20)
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
        Searches the loaded objects for the goal.
        Returns direction and distance if found.
        """
        if not self.objects:
            return {"status": "NO_MAP_DATA"}

        # 1. Clean the goal string to match object categories loosely
        # e.g. "Find the chair" -> "chair"
        target_label = goal_name.lower().replace("find the ", "").strip()
        
        # 2. Find closest matching object
        candidates = []
        for obj in self.objects:
            # Check if label matches (substring match is usually safer)
            if target_label in obj['label'].lower():
                candidates.append(obj)
        
        if not candidates:
            return {"status": "GOAL_NOT_IN_MAP", "target": target_label}

        # 3. Find the closest candidate to current pose
        # Pose is {x, y, z}, objects have {position: [x, z, -y]} from your load_map fix
        agent_pos = np.array([pose['x'], pose['y'], pose['z']])
        
        best_dist = float('inf')
        best_obj = None

        for obj in candidates:
            # We only care about X/Z distance for navigation on a flat floor
            # Obj pos in your load_map is [x, z, -y]? 
            # Standard Habitat is usually -Z forward. Let's assume your load_map conversion is trusted.
            obj_pos = np.array(obj['position']) 
            
            # Euclidian distance in 2D (x, z)
            # Assuming obj['position'] format is [x, y, z] or [x, z, -y] based on your load_map
            # Let's trust your load_map's fixed_pos: [raw[0], raw[2], -raw[1]] -> [x, z, y_up?]
            # Habitat standard is usually (x, y, z) where y is up.
            # We will calculate distance on X and Z planes.
            dist = math.sqrt((agent_pos[0] - obj_pos[0])**2 + (agent_pos[2] - obj_pos[1])**2)
            
            if dist < best_dist:
                best_dist = dist
                best_obj = obj

        if not best_obj:
            return {"status": "ERROR"}

        # 4. Calculate Angle to Target
        target_pos = best_obj['position'] # [x, z, y] based on your transform
        
        # Vector to target
        dx = target_pos[0] - agent_pos[0]
        dz = target_pos[1] - agent_pos[2] # Note: using index 1 from your fixed_pos for Z
        
        # Calculate absolute angle to target (0 to 360)
        # atan2 returns -pi to pi. -z is forward in habitat usually? 
        # Standard math: 0 is East (positive X).
        # Habitat: 0 is usually -Z. 
        # Let's calculate standard angle and adjust relative to agent heading.
        
        # Angle in rads
        target_angle_rad = math.atan2(dx, dz) # atan2(x, z) gives angle from Z axis
        target_angle_deg = math.degrees(target_angle_rad) % 360
        
        # Agent heading is 0..360.
        # Relative bearing: How much we need to turn.
        # If agent is 0 (facing -Z) and target is 90 (Positive X)
        heading = pose['heading']
        
        # Calculate smallest difference
        diff = target_angle_deg - heading
        if diff > 180: diff -= 360
        if diff < -180: diff += 360
        
        return {
            "status": "FOUND",
            "target_coords": target_pos,
            "distance": round(best_dist, 2),
            "bearing_diff": round(diff, 1), # Negative = Left, Positive = Right
            "found_category": best_obj['category']
        }
        

class LocalPlanner:
    def __init__(self, goal_threshold=0.25):
        self.goal_threshold = goal_threshold  # Stop if within 25cm of target
        self.stuck_count = 0

    def plan_action(self, current_pose, target_coords, lidar_blocked=False):
        """
        Calculates the next discrete action to reach target_coords (x, z).
        Note: Habitat uses (x, y, z) where y is Up/Down. We usually Nav on X/Z plane.
        """
        # 1. Unpack Coordinates
        # Habitat Pose: {'x': x, 'y': y, 'z': z, 'heading': degrees}
        rx, rz = current_pose['x'], current_pose['z']
        
        # Target (Handle 2D or 3D inputs)
        tx = target_coords[0]
        tz = target_coords[2] if len(target_coords) == 3 else target_coords[1]

        # 2. Calculate Distance and Angle
        dx = tx - rx
        dz = tz - rz
        dist = math.sqrt(dx**2 + dz**2)

        # 3. Check Success
        if dist < self.goal_threshold:
            print("🎯 Local Goal Reached!")
            return "stop"

        # 4. Calculate Heading Difference
        # Atan2 returns radians. We convert to degrees.
        # Note: Habitat's coordinate system usually requires -1 * math.degrees(...) 
        # but it depends on your specific sensor setup. 
        # Standard Math: 0 is East (X+), 90 is North (Z+).
        # Habitat: Often 0 is -Z. 
        
        target_heading_rad = math.atan2(dx, -dz) # Try this for Habitat standard
        target_heading_deg = math.degrees(target_heading_rad)
        
        # Normalize to [0, 360]
        if target_heading_deg < 0: target_heading_deg += 360
        
        # Current Heading
        current_heading = current_pose['heading'] % 360
        
        # Diff
        diff = target_heading_deg - current_heading
        
        # Normalize Diff to [-180, 180] for shortest turn
        if diff > 180: diff -= 360
        if diff < -180: diff += 360

        # 5. Logic Controller
        print(f"🧭 Nav Logic: Dist={dist:.2f}m | CurrHead={current_heading:.1f} | TgtHead={target_heading_deg:.1f} | Diff={diff:.1f}")

        # A. OBSTACLE AVOIDANCE (Simple Bumping)
        if lidar_blocked:
            self.stuck_count += 1
            print("🛡️ LiDAR Blocked! Taking evasive maneuver.")
            # If we keep hitting a wall, turn randomly to break free
            if self.stuck_count > 3:
                return "turn_left" 
            return "turn_right" # Default avoidance
        else:
            self.stuck_count = 0

        # B. ALIGNMENT (Turn before moving)
        # If we are off by more than 15 degrees, turn.
        if diff > 15:
            return "turn_left" # Check your coordinate system! Might be turn_right
        elif diff < -15:
            return "turn_right"

        # C. MOVEMENT
        return "move_forward"

_logger = None
map_handler = DualMapHandler()

# 1. LOGGER HANDLERS
def init_debugger(path): global _logger; _logger = DebugLogger(path)
def get_logger(): 
    print("📝 Retrieving Debug Logger")
    return _logger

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

def check_lidar_blockage(sim_instance):
    """Bridge function for agent.py to call check_pcd_collision"""
    if not sim_instance: return False
    pose = get_current_pose(sim_instance)
    is_blocked, reason = map_handler.check_pcd_collision(pose)
    if is_blocked:
        print(f"🛡️  LIDAR INTERVENTION: {reason}")
    return is_blocked

def parse_json_output(text):
    try:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match: return json.loads(match.group(0))
        return {}
    except: return {}

def create_perception_prompt(goal: str):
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
    
def visualize_alignment(sim, rgb_image, output_path="debug_alignment.png"):
    """Projects global PCD and Navigation Path onto camera view."""
    if map_handler.pcd_points is None: return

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
    pts = map_handler.pcd_points[::10]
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

    # 2. Project Navigation Path (if available)
    if map_handler.current_path:
        path_pts = np.array(map_handler.current_path)
        path_cam = (R_w2c @ path_pts.T).T + t_w2c
        
        # Filter path points in front of camera
        valid_mask = path_cam[:, 2] < -0.1
        path_cam_valid = path_cam[valid_mask]
        
        if len(path_cam_valid) > 1:
            u_path = (path_cam_valid[:, 0] / -path_cam_valid[:, 2]) * focal + cx
            v_path = (path_cam_valid[:, 1] / -path_cam_valid[:, 2]) * focal + cy
            
            path_points = []
            for i in range(len(u_path)):
                ui, vi = int(u_path[i]), int(v_path[i])
                path_points.append((ui, vi))
            
            # Draw lines
            for i in range(len(path_points) - 1):
                p1 = path_points[i]
                p2 = path_points[i+1]
                # Check bounds loosely
                if (0 <= p1[0] < w and 0 <= p1[1] < h) or (0 <= p2[0] < w and 0 <= p2[1] < h):
                    cv2.line(vis, p1, p2, (255, 255, 0), 2) # Cyan Path

    cv2.imwrite(output_path, vis)
    print(f"📸 Alignment Debug Saved: {output_path}")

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
        print("⚠️ No bounding box to draw. Variable 'bbox: ", bbox)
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