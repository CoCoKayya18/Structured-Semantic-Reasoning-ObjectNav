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
        self.root = debug_root
        self.step_count = 0
        self.log_file_path = os.path.join(self.root, "all_logs.txt")
        if os.path.exists(self.root): shutil.rmtree(self.root)
        os.makedirs(self.root, exist_ok=True)
        with open(self.log_file_path, "w") as f: f.write("=== VLN LOG ===\n\n")

    def log_perception(self, prompt, response):
        """Logs perception specific details."""
        step_dir = os.path.join(self.root, f"Step_{self.step_count:03d}")
        os.makedirs(step_dir, exist_ok=True)
        with open(os.path.join(step_dir, "perception_prompt.txt"), "w") as f: f.write(prompt)
        with open(os.path.join(step_dir, "perception_response.txt"), "w") as f: f.write(response)

    def log_step(self, image_path, prompt_text, response_text, action):
        self.step_count += 1
        step_dir = os.path.join(self.root, f"Step_{self.step_count:03d}")
        os.makedirs(step_dir, exist_ok=True)
        
        # 1. Always copy the current view
        if os.path.exists(image_path): 
            shutil.copy(image_path, os.path.join(step_dir, "view.png"))
            
        # 2. Always copy persistent debugs
        if os.path.exists("debug_lidar.png"): 
            shutil.copy("debug_lidar.png", os.path.join(step_dir, "lidar_collision_check.png"))
        if os.path.exists("debug_alignment.png"): 
            shutil.copy("debug_alignment.png", os.path.join(step_dir, "lidar_projection.png"))
            
        # 3. Conditional Artifacts - CLEANUP REQUIRED
        if os.path.exists("current_detection.png"):
            shutil.copy("current_detection.png", os.path.join(step_dir, "detection.png"))
            try: os.remove("current_detection.png") 
            except: pass
            
        if os.path.exists("debug_candidate_match.png"):
            shutil.copy("debug_candidate_match.png", os.path.join(step_dir, "candidate_match.png"))
            try: os.remove("debug_candidate_match.png")
            except: pass
        
        with open(os.path.join(step_dir, "prompt.txt"), "w") as f: f.write(prompt_text)
        with open(os.path.join(step_dir, "response.txt"), "w") as f: f.write(response_text)
        
        with open(self.log_file_path, "a") as f:
            f.write(f"STEP {self.step_count:03d} | {action.upper()}\n")
            f.write(f"--- PROMPT ---\n{prompt_text}\n--- RESPONSE ---\n{response_text}\n\n")

_logger = None
def init_debugger(path): global _logger; _logger = DebugLogger(path)
def get_logger(): return _logger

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

def project_world_point(agent, world_point, image_shape):
    """Projects a 3D point to 2D pixels. Returns (u, v, depth) or None."""
    # Get Sensor Specs & Transform (Robust to list/dict mismatch)
    sensor_specs = agent.agent_config.sensor_specifications
    sensor_uuid = None
    
    if isinstance(sensor_specs, list):
        for s in sensor_specs:
            if "rgb" in str(s.uuid).lower():
                sensor_uuid = str(s.uuid); break
        if sensor_uuid is None and len(sensor_specs) > 0:
            sensor_uuid = str(sensor_specs[0].uuid)
    elif hasattr(sensor_specs, "keys"):
        sensor_uuid = list(sensor_specs.keys())[0]

    if sensor_uuid is None or sensor_uuid not in agent._sensors: return None

    sensor = agent._sensors[sensor_uuid]
    
    trans_matrix = np.array(sensor.node.absolute_transformation())
    cam_pos = trans_matrix[0:3, 3]
    cam_rot_mat = trans_matrix[0:3, 0:3]
    R_w2c = cam_rot_mat.T
    t_w2c = -R_w2c @ cam_pos
    
    # Transform
    pt_cam = R_w2c @ world_point + t_w2c
    
    # Check Depth (-Z is forward in Habitat)
    if pt_cam[2] > -0.1: return None # Behind camera
    
    # Get Intrinsics
    h, w, _ = image_shape
    hfov = 90.0 # From config
    K = get_camera_matrix(w, h, hfov)
    
    # Project (Homogeneous)
    # Standard CV projection assumes Z-forward. Habitat is -Z forward.
    # We flip signs to map -Z world to +Z image depth
    p_img = K @ np.array([pt_cam[0], pt_cam[1], -pt_cam[2]])
    u = p_img[0] / p_img[2]
    v = p_img[1] / p_img[2]
    
    if 0 <= u < w and 0 <= v < h:
        return int(u), int(v), -pt_cam[2]
    return None

def match_candidate_to_view(sim, candidates, bbox, image_shape):
    """
    Instance Association: Finds the map candidate that projects INSIDE the Visual BBox.
    bbox: (x1, y1, x2, y2)
    Returns: (best_candidate_point, score, stats_dict)
    """
    agent = sim.get_agent(0)
    best_cand = None
    min_dist = float('inf')
    stats = {
        "candidates_tested": len(candidates),
        "matches_in_view": 0,
        "best_score": 9999.0
    }
    
    x1, y1, x2, y2 = bbox
    bbox_center = ((x1 + x2) / 2, (y1 + y2) / 2)
    
    # --- DEBUG VISUALIZATION SETUP ---
    debug_img_path = "current_detection.png"
    if os.path.exists(debug_img_path):
        debug_img = cv2.imread(debug_img_path)
    else:
        debug_img = np.zeros((image_shape[0], image_shape[1], 3), np.uint8)
    
    print(f"🔍 Matching {len(candidates)} candidates to bbox {bbox}...")
    
    for i, cand in enumerate(candidates):
        proj = project_world_point(agent, cand, image_shape)
        if proj:
            u, v, depth = proj
            stats["matches_in_view"] += 1
            
            # Draw all candidates in Blue
            cv2.circle(debug_img, (u, v), 5, (255, 0, 0), -1)
            cv2.putText(debug_img, f"#{i}", (u+5, v), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)

            # 1. Containment Check
            is_inside = (x1 <= u <= x2) and (y1 <= v <= y2)
            
            # 2. Depth Check (Sanity: Don't match ghosts 10m away)
            is_reasonable_depth = depth < 6.0
            
            if is_inside and is_reasonable_depth:
                # 3. Distance Score (Closer to center of bbox is better)
                dist_to_center = math.sqrt((u - bbox_center[0])**2 + (v - bbox_center[1])**2)
                
                print(f"   -> Cand {i} INSIDE! DistToCenter: {dist_to_center:.1f}, Depth: {depth:.1f}m")
                
                if dist_to_center < min_dist:
                    min_dist = dist_to_center
                    best_cand = cand
                    # Draw Match Line
                    cv2.line(debug_img, (u, v), (int(bbox_center[0]), int(bbox_center[1])), (0, 255, 0), 2)
    
    # Highlight best match
    if best_cand is not None:
        proj = project_world_point(agent, best_cand, image_shape)
        if proj:
            u, v, _ = proj
            cv2.circle(debug_img, (u, v), 8, (0, 255, 0), 2)
            cv2.putText(debug_img, "LOCKED", (u, v-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    cv2.imwrite("debug_candidate_match.png", debug_img)
    stats["best_score"] = min_dist if best_cand is not None else 9999.0
    return best_cand, min_dist, stats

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
        self.goal_in_map = True
        self.locked_goal_name = None
        self.current_cand_idx = 0
        self.current_path = []
        
        # Hysteresis for locking
        self.potential_lock_target = None
        self.lock_confirm_counter = 0

    def init_config(self, dualmap_root, layout_path_override=None):
        self.root = dualmap_root
        self.layout_path = layout_path_override

    def load_map(self, scene_id):
        if self.current_scene_id != scene_id:
            self.locked_target = None
            self.candidates = []
            self.locked_goal_name = None
            self.current_path = []
            self.potential_lock_target = None
            self.lock_confirm_counter = 0
            
        if self.current_scene_id == scene_id: return
        
        rotation_fix = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
        print(f"🗺️  Loading Map from {self.root}")

        pcd_path = self.layout_path if self.layout_path else os.path.join(self.root, scene_id, "layout.pcd")
        if os.path.exists(pcd_path):
            try:
                pcd = o3d.io.read_point_cloud(pcd_path)
                pts = np.asarray(pcd.points)
                pts = pts @ rotation_fix.T 
                self.pcd_points = pts
                self.pcd_tree = KDTree(pts)
                print(f"🗺️  LiDAR Ready: {len(pts)} points.")
            except: pass
        
        # Load Semantics
        nav_path = os.path.join(self.root, scene_id, "agent_map", "nav_graph.json")
        if not os.path.exists(nav_path):
            nav_path = os.path.join(self.root, scene_id, "agent_map", "agent_map_summary.json")

        if os.path.exists(nav_path):
            with open(nav_path) as f: 
                data = json.load(f)
                raw_objects = data.get('nodes', data.get('objects', []))
            self.objects = []
            for obj in raw_objects:
                raw_pos = np.array(obj['position'])
                fixed_pos = [raw_pos[0], raw_pos[2], -raw_pos[1]]
                obj['position'] = fixed_pos
                self.objects.append(obj)
            print(f"📦 Objects Loaded: {len(self.objects)}.")
        
        # Load Grid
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
        rad = math.radians(h) # Positive h for correct turning
        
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
        
        # Danger Box
        in_z = (z_local > -0.60) & (z_local < 0.10)
        in_x = (x_local > -0.20) & (x_local < 0.20)
        in_box = in_z & in_x
        
        hits = np.sum(in_box)
        
        # Visualizer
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

    def reject_current_candidate(self):
        """Feature 4: Switch to next candidate."""
        if self.current_cand_idx < len(self.candidates) - 1:
            self.current_cand_idx += 1
            print(f"⚠️ REJECTING candidate. Switching to candidate #{self.current_cand_idx}")
            return True
        print("❌ All candidates exhausted.")
        return False

    def update_lock(self, candidate):
        """
        Multi-frame confirmation for visual locking.
        Returns True if a NEW lock is confirmed.
        """
        # If we are already locked to this exact point, do nothing
        if self.locked_target is not None and np.array_equal(self.locked_target, candidate):
            return False

        # If matching previous potential, increment
        if self.potential_lock_target is not None and np.array_equal(self.potential_lock_target, candidate):
            self.lock_confirm_counter += 1
        else:
            # Reset
            self.potential_lock_target = candidate
            self.lock_confirm_counter = 1
            
        print(f"🔒 Visual Match Confirmation: {self.lock_confirm_counter}/3")
        
        # Lock confirmed?
        if self.lock_confirm_counter >= 3:
            print(f"🔒 LOCK CONFIRMED on {candidate}!")
            self.locked_target = candidate
            self.potential_lock_target = None
            self.lock_confirm_counter = 0
            return True # Signal that a switch happened
            
        return False

    def get_candidates(self, pose, goal_name):
        """Returns ALL valid candidates on the current floor."""
        curr = np.array([pose['x'], pose['y'], pose['z']])
        
        if self.locked_goal_name != goal_name:
            self.locked_goal_name = goal_name
            self.candidates = []
            self.current_cand_idx = 0
            
            goal_key = goal_name.lower().replace("find the ", "").strip()
            all_targets = [o['position'] for o in self.objects if goal_key in o['label'].lower()]
            
            # Floor Filter: Only keep targets on robot's floor
            self.candidates = [np.array(t) for t in all_targets if abs(t[1] - curr[1]) < 1.2]
            
            # Initial sort by distance to robot
            self.candidates.sort(key=lambda t: np.linalg.norm(t - curr))
        
        return self.candidates

    def get_semantic_context(self, pose, goal_name):
        """Returns navigation hint. RESPECTS locked_target."""
        curr = np.array([pose['x'], pose['y'], pose['z']])
        self.current_path = [] # Reset path
        
        # 1. Update/Get Candidates (Initial populate)
        cands = self.get_candidates(pose, goal_name)
        
        if not cands:
             self.goal_in_map = False
             return "Goal NOT in map. SEARCH MODE.", 99.9, False
        
        self.goal_in_map = True

        # 2. Determine Target
        # FIX: Check if we have a locked target first!
        if self.locked_target is not None:
             targ_arr = self.locked_target
             print(f"🔒 USING LOCKED TARGET: {targ_arr}")
        else:
             # Default to closest if not locked
             if self.current_cand_idx >= len(self.candidates):
                 return "All candidates failed. SEARCH MODE.", 99.9, False
             targ_arr = np.array(self.candidates[self.current_cand_idx])

        dist_3d = np.linalg.norm(targ_arr - curr)
        print(f"📍 ACTIVE TARGET: {targ_arr} (Dist: {dist_3d:.2f}m)")

        # 3. Pathfinding
        path = None
        if self.floors_meta:
            floor = min(self.floors_meta, key=lambda f: abs(f['floor_y'] - pose['y']))
            if floor['floor_index'] not in self.loaded_grids:
                grid_path = os.path.join(self.root, self.current_scene_id, "agent_map", floor['file'])
                if os.path.exists(grid_path):
                    self.loaded_grids[floor['floor_index']] = np.load(grid_path)
            
            if floor['floor_index'] in self.loaded_grids:
                grid = self.loaded_grids[floor['floor_index']]
                ox, oz = floor['origin']
                res = floor['resolution']
                
                sr, sc = int((pose['z'] - oz)/res), int((pose['x'] - ox)/res)
                gr, gc = int((targ_arr[2] - oz)/res), int((targ_arr[0] - ox)/res)
                
                h, w = grid.shape
                sr = np.clip(sr, 0, h-1); sc = np.clip(sc, 0, w-1)
                gr = np.clip(gr, 0, h-1); gc = np.clip(gc, 0, w-1)
                
                path = self._astar(grid, (sr, sc), (gr, gc))
                
                # Store path for visualization
                if path:
                    self.current_path = []
                    for r, c in path:
                        # Convert grid back to world (approximate)
                        wx = (c * res) + ox
                        wz = (r * res) + oz
                        self.current_path.append([wx, pose['y'], wz])
        
        target_vec = (0, 0)
        is_subgoal = False
        
        if path and len(path) > 10:
            wp_idx = min(len(path)-1, 15) 
            wr, wc = path[wp_idx]
            wx = (wc * res) + ox
            wz = (wr * res) + oz
            target_vec = (wx - pose['x'], wz - pose['z'])
            is_subgoal = True
        else:
            target_vec = (targ_arr[0] - pose['x'], targ_arr[2] - pose['z'])
            is_subgoal = False
            
        dx, dz = target_vec
        angle = math.degrees(math.atan2(dx, dz))
        diff = (angle - pose['heading'] + 180) % 360 - 180
        
        direction = "FRONT"
        if diff < -45: direction = "RIGHT"
        elif diff > 45: direction = "LEFT"
        
        label = "WAYPOINT" if is_subgoal else f"TARGET"
        return f"{label}: Move {direction} (Bearing {diff:.0f}°), Dist {dist_3d:.1f}m", dist_3d, True

    def _astar(self, grid, start, goal):
        if grid[start] == 1 or grid[goal] == 1: return None
        opens = [(0, start)]; came_from = {}; g_score = {start: 0}
        ct = 0
        while opens:
            curr = heapq.heappop(opens)[1]
            ct += 1
            if ct > 5000: return None
            if curr == goal:
                path = []
                while curr in came_from: path.append(curr); curr = came_from[curr]
                return path[::-1]
            for dr, dc in [(0,1), (0,-1), (1,0), (-1,0)]:
                nxt = (curr[0]+dr, curr[1]+dc)
                if 0 <= nxt[0] < grid.shape[0] and 0 <= nxt[1] < grid.shape[1] and grid[nxt] == 0:
                    new_g = g_score[curr] + 1
                    if new_g < g_score.get(nxt, float('inf')):
                        g_score[nxt] = new_g
                        h = abs(nxt[0]-goal[0]) + abs(nxt[1]-goal[1])
                        heapq.heappush(opens, (new_g + h, nxt))
                        came_from[nxt] = curr
        return None

map_handler = DualMapHandler()

def parse_json_output(text):
    try:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match: return json.loads(match.group(0))
        return {}
    except: return {}

def create_perception_prompt(goal):
    return (
        f"Goal: {goal}\nAnalyze image for safety and goal.\n"
        "Output strictly JSON:\n{\n"
        '  "goal_visible": true/false,\n'
        '  "confidence": "low"/"med"/"high"\n'
        "}"
    )

def create_decision_prompt(goal, pose, map_hint, perception_json, allowed_actions, history_summary, stuck_count, mode="MAP_GUIDED"):
    return (
        f"GOAL: {goal}\nPOSE: {pose}\nMODE: {mode}\nMAP HINT: {map_hint}\n"
        f"PERCEPTION: {json.dumps(perception_json)}\n"
        f"HISTORY: {history_summary}\nSTUCK COUNT: {stuck_count}\n\n"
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

def draw_detection(image_path, box_str, label, output_path="debug_detection.png"):
    img = cv2.imread(image_path)
    if img is None: return None
    h, w, _ = img.shape
    coords = re.findall(r"\d+", box_str)
    if len(coords) >= 4:
        y1 = int(int(coords[0]) / 1000 * h)
        x1 = int(int(coords[1]) / 1000 * w)
        y2 = int(int(coords[2]) / 1000 * h)
        x2 = int(int(coords[3]) / 1000 * w)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        text = f"{label}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(img, text, (x1, y1 - 5), font, 0.6, (0, 0, 0), 2)
        cv2.imwrite(output_path, img)
        print(f"🎯 Detection saved to {output_path}")
        return (x1, y1, x2, y2)
    return None