import torch
import math
import random
import json
import re
import numpy as np
from transformers import AutoModelForVision2Seq, AutoProcessor
from PIL import Image
import tools 
import tracker
import os
import cv2

class AgentState:
    """Tracks physical state and behavioral patterns."""
    def __init__(self):
        self.prev_pose = None
        self.last_action = None
        self.history = [] 
        
        # Physical Collision Tracking
        self.blocked_forward_cooldown = 0
        self.stuck_counter = 0 # Consecutive physical blocks
        self.zero_movement_counter = 0
        self.collision_counter = 0
        self.blocked_steps_consecutive = 0
        self.recovery_escape_direction = None
        
        # Behavioral Tracking (Oscillation)
        self.oscillation_score = 0 # Detects L/R/L/R patterns
        
        self.recovery_memory = []
        
        # Progress Tracking
        self.last_dist_to_goal = 99.9
        self.bad_progress_counter = 0
        self.failure_reason = "timeout"
        
        self.goal_reached = False  

    def update(self, current_pose, action_taken):
        """Updates state, returns collision flag."""
        moved_dist = 0.0
        collision_proxy = False

        if self.prev_pose:
            dx = current_pose['x'] - self.prev_pose['x']
            dy = current_pose['y'] - self.prev_pose['y']
            dz = current_pose['z'] - self.prev_pose['z']
            moved_dist = math.sqrt(dx**2 + dz**2) 

        # 1. Collision Check (Did we move when we tried to?)
        if self.last_action == "move_forward" and moved_dist < 0.05:
            collision_proxy = True
            self.blocked_forward_cooldown = 2
            self.stuck_counter += 1
            print(f"⚠️ STUCK: Moved {moved_dist:.3f}m")
        else:
            self.blocked_forward_cooldown = max(0, self.blocked_forward_cooldown - 1)
            if self.last_action == "move_forward":
                self.stuck_counter = 0

        self.prev_pose = current_pose
        self.last_action = action_taken
        
        return collision_proxy, moved_dist

class VLNAgent:
    def __init__(self, agent_config, scene_id, episode_number):
        self.cfg = agent_config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.state = AgentState()
        self.state_mode = "INITIALIZATION"  # Options: INTIALIZATION, MAP_TRACKING, VISION_TRACKING, VISION_EXPLORATION
        
        self.scene_id = scene_id
        self.episode_number = episode_number
        
        self.objectPerceptionTracker = tracker.PerceptionTracker()
        self.IMG_W = self.cfg.habitatImage.imageWidth
        self.IMG_H = self.cfg.habitatImage.imageHeight
        
        self.mapHandler = tools.DualMapHandler(dualmap_root=self.cfg.dualmap_dir)
        self.logger = tools.DebugLogger(os.path.join(self.cfg.data_path, self.scene_id, self.episode_number))
        self.planner = tools.GridPlanner(os.path.join(self.cfg.data_path, self.scene_id, self.episode_number, "debug_planner"))
        
        # Load the model
        self._load_model()
        
        # Load the map
        self.mapHandler.load_map(self.scene_id)
        
        # Goal coordinates
        self.map_target_coords = None
        self.last_vision_coords = None
        self.exploration_coords = None
        self.current_target_coords = None
        
        self.target_history = []
        self.exploration_history = []
        self.exploration_timer = 0
        
        self.initial_turn = 0
        
        self.verification_sequence = 0
        
        self.target_lost_counter = 0

    def _load_model(self):
        print(f"🤖 Loading Model: {self.cfg.model_path}\n")
        try:
            self.processor = AutoProcessor.from_pretrained(self.cfg.model_path, trust_remote_code=True)
            q_config = {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": torch.bfloat16}
            self.model = AutoModelForVision2Seq.from_pretrained(self.cfg.model_path, device_map="auto", trust_remote_code=True, quantization_config=q_config).eval()
        except Exception as e: print(f"❌ Model Load Failed: {e}\n"); raise e
            
    def _generate(self, image_path, prompt):
        messages = [{"role": "user", "content": [{"type": "image", "image": image_path}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[Image.open(image_path)], padding=True, return_tensors="pt").to(self.device)
        with torch.no_grad(): generated_ids = self.model.generate(**inputs, max_new_tokens=300)
        return self.processor.batch_decode(generated_ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]

    def _get_allowed_actions(self, lidar_blocked, map_context):
        allowed = ["turn_left", "turn_right", "move_forward", "stop"]
        if "GOAL_ZONE" in map_context: return ["stop"]
        path_blocked, block_reason =  lidar_blocked
        if self.state.blocked_forward_cooldown > 0 or path_blocked:
            if "move_forward" in allowed: allowed.remove("move_forward")
        return allowed
    
    def get_last_agent_state(self):
        return self.state_mode
    
    def save_thesis_map(self, path_history, output_dir):
        """
        Generates a thesis-quality map for the floor the robot was actually on.
        """
        
        print("🎨 Generating Thesis-Quality Map...")
        
        if not path_history:
            print("   ⚠️ No path history to draw.")
            return

        # 1. Determine Correct Floor
        avg_y = sum(p[1] for p in path_history) / len(path_history)
        
        best_floor_idx = 0
        min_diff = float('inf')
        
        # Find the floor grid closest to the robot's height
        for idx, data in self.mapHandler.floor_grids.items():
            diff = abs(avg_y - data['height'])
            if diff < min_diff:
                min_diff = diff
                best_floor_idx = idx
                
        print(f"   🏢 Detected Floor: {best_floor_idx} (Robot Y={avg_y:.2f}m)")
        
        grid_data = self.mapHandler.floor_grids.get(best_floor_idx)
        if not grid_data:
            print(f"   ⚠️ No grid data found for floor {best_floor_idx}.")
            return

        # Unpack Map Data
        grid = grid_data['grid'] 
        ox, oz = grid_data['origin_x'], grid_data['origin_z']
        res = grid_data['resolution']
        
        # 2. Create Base Image (High Contrast)
        h, w = grid.shape
        map_img = np.ones((h, w, 3), dtype=np.uint8) * 255 
        
        # Draw Walls (Dark Grey)
        mask = grid == 1
        map_img[mask] = [50, 50, 50] 
        
        # 3. Convert Path World -> Grid
        grid_points = []
        for wx, wy, wz in path_history:
            # Standard Map Conversion
            gx = int((wx - ox) / res)
            gz = int((wz - oz) / res)
            
            # Clip to bounds
            gx = max(0, min(w-1, gx))
            gz = max(0, min(h-1, gz))
            grid_points.append([gx, gz])
        
        pts = np.array(grid_points, np.int32)
        pts = pts.reshape((-1, 1, 2))
        
        # 4. Draw Path (Professional Blue)
        cv2.polylines(map_img, [pts], False, (255, 144, 30), thickness=2, lineType=cv2.LINE_AA)
        
        # Draw targets
        if hasattr(self, 'target_history') and self.target_history:
            for target in self.target_history:
                tx, ty, tz = target
                
                # Floor Check: Only draw if height matches current map (+/- 1.5m)
                if abs(ty - grid_data['height']) < 1.5:
                    tgx = int((tx - ox) / res)
                    tgz = int((tz - oz) / res)
                    
                    # Bounds Check
                    if 0 <= tgx < w and 0 <= tgz < h:
                        # Draw Orange Circle (BGR: 0, 165, 255)
                        # cv2.circle(map_img, (tgx, tgz), 3, (0, 165, 255), -1, cv2.LINE_AA)
                        
                        purple = (255, 0, 200)
                        # Offset defines arm length (size = off*2 + 1 pixels)
                        off = 3 
                        # Line thickness
                        thick = 2
                        
                        # Draw Line 1 (\) Top-Left to Bottom-Right
                        cv2.line(map_img, (tgx-off, tgz-off), (tgx+off, tgz+off), purple, thick, cv2.LINE_AA)
                        # Draw Line 2 (/) Top-Right to Bottom-Left
                        cv2.line(map_img, (tgx+off, tgz-off), (tgx-off, tgz+off), purple, thick, cv2.LINE_AA)
                        
        
        # 5. Draw Start & End
        start_pt = tuple(grid_points[0])
        end_pt = tuple(grid_points[-1])
        
        cv2.circle(map_img, start_pt, 2, (0, 200, 0), -1, cv2.LINE_AA) # Green Start
        cv2.circle(map_img, end_pt, 2, (0, 0, 255), -1, cv2.LINE_AA)   # Red End
        
        # 6. Flip (Maps are often upside down)
        map_img = cv2.flip(map_img, 0) 
        
        # 7. Save
        scene_hash = self.scene_id
        save_path = os.path.join(output_dir, f"{scene_hash}_floor_{best_floor_idx}_thesis_map.png")
        cv2.imwrite(save_path, map_img)
        print(f"   ✨ Saved to: {save_path}")
        
    def save_debug_hud(self, rgb_path, current_step, action, decision_reason, goal):
        """
        Creates a 'Video Game HUD' overlay on the robot's vision.
        Shows: State, Action, Locked Target, and Blockage status.
        """
        
        # Load Image
        if isinstance(rgb_path, str):
            img = cv2.imread(rgb_path)
        else:
            img = rgb_path.copy() # Assuming it's a numpy array
            
        h, w, _ = img.shape
        
        # 1. Draw Status Bar (Top)
        # Green for Vision Tracking, Blue for Map, Orange for Recovery
        colors = {
            "INITIALIZATION": (200, 200, 200),
            "VISION_TRACKING": (0, 255, 0),     # Green
            "MAP_TRACKING": (255, 0, 0),        # Blue
            "VISION_EXPLORATION": (0, 165, 255),# Orange
            "RECOVERY": (0, 0, 255)             # Red
        }
        status_color = colors.get(self.state_mode, (100, 100, 100))
        
        # Draw top banner
        cv2.rectangle(img, (0, 0), (w, 60), status_color, -1)
        
        # Text: State Mode & Step
        text = f"STEP {current_step} | State: {self.state_mode} | Goal: {goal}"
        cv2.putText(img, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # 2. Draw Action Arrow (Center Screen)
        # Visualizes what the robot decided to do
        center = (w // 2, h // 2)
        if action == "turn_left":
            cv2.arrowedLine(img, (center[0]+50, center[1]), (center[0]-50, center[1]), (0, 255, 255), 3)
        elif action == "turn_right":
            cv2.arrowedLine(img, (center[0]-50, center[1]), (center[0]+50, center[1]), (0, 255, 255), 3)
        elif action == "move_forward":
            cv2.arrowedLine(img, (center[0], center[1]+50), (center[0], center[1]-50), (0, 255, 255), 3)

        # 3. Draw The "Reason" (Bottom)
        # Why did we do this?
        cv2.rectangle(img, (0, h-40), (w, h), (0, 0, 0), -1)
        cv2.putText(img, f"REASON: {decision_reason}", (10, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        # 4. Save
        debug_dir = os.path.join(self.cfg.data_path, self.scene_id, self.episode_number, "hud_debug")
        os.makedirs(debug_dir, exist_ok=True)
        cv2.imwrite(f"{debug_dir}/step_{current_step:03d}.png", img)

    def get_action_procedual(self, rgb_image_path, depth_image_path, goal, current_pose, current_step, sim_instance=None):
        
        decision_reason = "Default exploration"
        
        # Update current robot state and check for collisions
        collision_proxy, moved_dist = self.state.update(current_pose, self.state.last_action)
        
        if self.state_mode != "INITIALIZATION" and self.state_mode != "RECOVERY":
            if moved_dist <= 0.10 and self.state.last_action == "move_forward":
                self.state.zero_movement_counter += 1
            else:
                self.state.zero_movement_counter = 0
                
            if collision_proxy:
                self.state.collision_counter += 1
            else:
                self.state.collision_counter = 0
        
        
        is_stuck = (self.state.stuck_counter >= 3 or self.state.zero_movement_counter >= 4 or self.state.collision_counter >= 3)
        
        if is_stuck and self.state_mode != "RECOVERY":
            print(f"🆘 STUCK DETECTED. Switching to RECOVERY.")
            decision_reason = "Stuck detected (Collision/No Move)"
            self.state_mode = "RECOVERY"
            self.state.recovery_steps = 0
            
            # Reset triggers immediately so we don't re-enter later
            self.state.zero_movement_counter = 0
            self.state.collision_counter = 0
            self.state.stuck_counter = 0
            
            # DECIDE ESCAPE DIRECTION ONCE (Deterministic Entry)
            # Check Lidar now to pick a side, then stick to it.
            is_blocked, obs_info = self.mapHandler.check_pcd_collision(current_pose, os.path.dirname(rgb_image_path))
            if isinstance(obs_info, tuple) and obs_info[0] > 0:
                # Obstacle on Right -> Escape Left
                self.state.recovery_escape_direction = "turn_left" 
                print("   -> Strategy: Obstacle on Right. Committing to LEFT escape.")
            else:
                # Obstacle on Left (or unknown) -> Escape Right
                self.state.recovery_escape_direction = "turn_right" 
                print("   -> Strategy: Obstacle on Left/Front. Committing to RIGHT escape.")

        # --- RECOVERY MODE EXECUTION ---
        if self.state_mode == "RECOVERY":
            print(f"🩹 RECOVERY SEQ: Step {self.state.recovery_steps}")
            self.state.recovery_steps += 1
            
            # --- STEP 1: SENSE SITUATION (With Short Memory) ---
            is_lidar_blocked, obs_info = self.mapHandler.check_pcd_collision(current_pose, os.path.dirname(rgb_image_path))
            
            # 1. Manage Memory
            # If we turned last step, old relative coordinates are invalid -> Clear Memory
            if "turn" in str(self.state.last_action):
                self.state.recovery_memory = []
            
            # Add current reading to memory if it's a valid hit
            if is_lidar_blocked and isinstance(obs_info, tuple):
                self.state.recovery_memory.append(obs_info)
            else:
                # If clear, append None or specific marker? 
                # Better: just don't append a "hit". 
                # But we want to 'age out' old hits, so we append 'None' representing clear space.
                self.state.recovery_memory.append(None)
                
            # Keep only last 3 frames
            if len(self.state.recovery_memory) > 3:
                self.state.recovery_memory.pop(0)

            # 2. Determine Blockage (The "Any" Rule)
            # Front is blocked if CURRENT frame says so, OR if recent frames said so (and we haven't turned)
            front_blocked = False
            
            # Iterate through memory (includes current frame if we just appended it)
            for detection in self.state.recovery_memory:
                if detection is not None:
                    obs_x, obs_z = detection
                    
                    # Precise Blockage Check (Width AND Depth)
                    is_center = abs(obs_x) < 0.35 
                    is_close = abs(obs_z) < 0.6 
                    
                    if is_center and is_close:
                        front_blocked = True
                        # If *any* recent frame confirms blockage, stop checking.
                        # This prevents "Sensor Flicker" from tricking us.
                        break
            
            if is_lidar_blocked and not front_blocked:
                 # Debug only if we have a current hit that we are ignoring
                 obs_x, obs_z = obs_info if isinstance(obs_info, tuple) else (0,0)
                 print(f"   -> Lidar hit at X={obs_x:.2f}/Z={obs_z:.2f}, but deemed passable.")

            # --- STEP 2: DECIDE IF FREE ---
            if self.state.recovery_steps > 1:
                if moved_dist > 0.15 and not front_blocked and not collision_proxy:
                    print("✅ FREEDOM! Agent is free. Resuming mission.")
                    
                    # 1. Reset counters
                    self.state.recovery_steps = 0
                    self.state.stuck_counter = 0
                    
                    # 2. Clear Targets (Brain Wipe)
                    self.current_target_coords = None
                    self.exploration_coords = None
                    self.mapHandler.unlock_target()
                    self.objectPerceptionTracker.unlock_vision_target()
                    
                    # 3. Clear Stale Vision Data
                    self.last_vision_coords = None
                    if hasattr(self, 'scan_candidates'):
                        self.scan_candidates = {}
                    
                    # 4. Stabilize
                    self.state_mode = "INITIALIZATION"
                    decision_reason = "Recovery Success: Freed"
                    return "turn_right", decision_reason

            # --- STEP 5: HARD LIMIT ---
            if self.state.recovery_steps > 20:
                print("💀 RECOVERY FAILED. Robot is wedged. Ending episode.")
                decision_reason = "Recovery failed (Timeout)"
                return "stop", decision_reason

            # --- DETERMINISTIC SEQUENCE ---
            step = self.state.recovery_steps
            escape_turn = self.state.recovery_escape_direction
            
            # Crash Detection: Grinding (no move) OR Hard Bump
            just_crashed = (self.state.last_action == "move_forward") and (collision_proxy or moved_dist < 0.05)

            if just_crashed:
                print("   ⚠️ Crash/Stall detected during recovery move.")

            # SEQUENCE LOGIC
            if step <= 2:
                action = escape_turn
                decision_reason = f"Recovery Init: Breaking contact ({step}/2)"
                
            elif step == 3:
                # Try to move, BUT only if front is actually clear AND we didn't just stall
                if not front_blocked and not just_crashed:
                    action = "move_forward"
                    decision_reason = "Recovery: Path clear, attempting escape"
                else:
                    action = escape_turn
                    decision_reason = "Recovery: Front blocked/crashed, skipping move"

            elif step == 4:
                action = escape_turn
                decision_reason = "Recovery: Re-orienting"
                
            elif step == 5:
                # Second move attempt. BE STRICT.
                if just_crashed or front_blocked:
                    action = escape_turn
                    decision_reason = "Recovery: Anti-Spam (Stall detected), forcing turn"
                else:
                    action = "move_forward"
                    decision_reason = "Recovery: Attempting move again"
            
            # --- ESCALATION (Smart Wander) ---
            else:
                # FIX B: Re-evaluate Strategy at Step 10
                # Maybe we turned enough that the wall is now on the OTHER side?
                if step == 10 and is_lidar_blocked and isinstance(obs_info, tuple):
                    obs_x, _ = obs_info
                    # Recalculate best turn: If obs is on right (>0), turn left.
                    new_strategy = "turn_left" if obs_x > 0 else "turn_right"
                    
                    if new_strategy != self.state.recovery_escape_direction:
                        print(f"   🔄 [Escalation] Situation changed (X={obs_x:.2f}). Switching strategy to {new_strategy}.")
                        self.state.recovery_escape_direction = new_strategy
                        escape_turn = new_strategy # Apply immediately

                if front_blocked or just_crashed:
                    # Toggle direction occasionally (every 5 steps) to avoid circles
                    # BUT respect the re-evaluated direction from Step 10
                    if step % 5 == 0 and step != 10:
                        action = "turn_left" if escape_turn == "turn_right" else "turn_right"
                        decision_reason = "Escalation: Inverting turn direction"
                    else:
                        action = escape_turn
                        decision_reason = "Escalation: Scanning for space"
                else:
                    action = "move_forward"
                    decision_reason = "Escalation: Charging forward"

            self.state.last_action = action
            return action, decision_reason
        
        # 1. Update State
        print(f"🧠 Agent State | Moved: {moved_dist:.3f}m | StuckCount: {self.state.stuck_counter} | OscillationScore: {self.state.oscillation_score} \n")
            
        # Check blockade infront of the robot
        lidar_blocked = self.mapHandler.check_pcd_collision(current_pose, os.path.dirname(rgb_image_path))
        
        # General Perception 
        general_perception_prompt = tools.create_general_perception_prompt()
        general_perception_raw = self._generate(rgb_image_path, general_perception_prompt)
        general_perception_json = tools.parse_json_output(general_perception_raw)
        
        # Extract labels
        found_objects = [obj.get("label", "").lower() for obj in general_perception_json.get("objects", [])]
        print(f"🧪 General Scan Found: {found_objects}")
        
        # --- STEP 2: CONDITIONAL TARGET CHECK ---
        is_goal_visible = False
        
        # The Check: Is the target part of the general perception answer?
        goal_key = goal.lower().replace("find the ", "").strip()
        possible_match = any(goal_key in label for label in found_objects)
        
        vision_target = None
        target_perception_prompt = ""
        target_perception_raw = ""
        target_perception_json = {}

        if possible_match:
            print(f"🎯 Goal '{goal}' detected in general scan! Verifying details...\n")
            
            # Run the target seacrhing prompt
            target_perception_prompt = tools.create_target_perception_prompt(goal)
            target_perception_raw = self._generate(rgb_image_path, target_perception_prompt)
            target_perception_json = tools.parse_json_output(target_perception_raw)
            is_goal_visible = target_perception_json.get("goal_visible", False)
        
            # Track detections
            scaled_detection = tools.scale_bounding_box(target_perception_json.get("bbox", [0,0,0,0]), img_width=self.IMG_W, img_height=self.IMG_H)       
            scaled_detection = {
                "bbox": scaled_detection,
                "confidence": target_perception_json.get("confidence", "low")
            }
        
            self.objectPerceptionTracker.update(scaled_detection, img_size=(self.IMG_H, self.IMG_W))
            vision_target = self.objectPerceptionTracker.get_best_target()

            if vision_target:
                print(f"🎯 PERCEPTION TRACKER: {vision_target['status'].upper()} (Score: {vision_target['score']}) | Side: {vision_target['side']} | ID: {vision_target['id']}\n")

                if vision_target['status'] == "high" and vision_target['confirmed'] and (self.state_mode == "MAP_TRACKING" or self.state_mode == "VISION_EXPLORATION") :
                    self.state_mode = "VISION_TRACKING"
                    self.objectPerceptionTracker.lock_vision_target(vision_target)

            else:
                print("👀 PERCEPTION TRACKER: Searching...\n")
        
        else:
            print(f"⏩ Goal '{goal}' NOT seen in general scan. Skipping detailed check.\n")
        
        # State INTIALIZATION -> Make 360 turn to scan environment
        # State INITIALIZATION -> Make 360 turn to scan environment
        if self.state_mode == "INITIALIZATION":
            print("🎯 STATE MODE: INITIALIZATION")
            
            # 1. RESET CANDIDATES ON START
            # Ensure we start with a clean slate at the beginning of the spin
            if self.initial_turn == 0:
                self.scan_candidates = {} # Use Dict for easy ID deduplication
                print("   ✨ Started new scan sequence. Candidates cleared.")

            # 2. COLLECT & DEDUPLICATE CANDIDATES
            # Only consider "decent" detections to avoid storing garbage
            if vision_target and vision_target.get('score', 0) > 0.6:
                obj_id = vision_target.get('id', 'unknown')
                
                # Calculate fresh 3D coordinates
                temp_coords = self.objectPerceptionTracker.get_3d_coordinates(
                    vision_target, depth_image_path, current_pose
                )
                
                if temp_coords:
                    dist = math.sqrt((temp_coords[0] - current_pose['x'])**2 + (temp_coords[2] - current_pose['z'])**2)
                    
                    # DEDUPLICATION LOGIC:
                    # If this ID is new, OR if this new detection has a better score than the old one, store it.
                    current_best = self.scan_candidates.get(obj_id)
                    if current_best is None or vision_target['score'] > current_best['score']:
                        self.scan_candidates[obj_id] = {
                            'target': vision_target,
                            'coords': temp_coords,
                            'score': vision_target['score'],
                            'dist': dist
                        }
                        print(f"   📝 Updated Candidate {obj_id}: Score {vision_target['score']:.2f} at {dist:.2f}m")

            # 3. INCREMENT TURN
            self.initial_turn += 15
            
            # 4. END OF SPIN: DECISION LOGIC
            if self.initial_turn > 345:    
                print("🔄 Scan Complete. Evaluating targets (Distance Priority)...")
                
                # --- PREPARE DATA ---
                
                # A. Get Best Visual Candidate (Closest among High Confidence)
                best_vis_candidate = None
                
                # Convert dict to list
                all_candidates = list(self.scan_candidates.values())
                # Filter: strictly enforce high confidence threshold
                valid_candidates = [c for c in all_candidates if c['score'] > 0.6]
                
                if valid_candidates:
                    # Sort by DISTANCE (ascending) -> "Closest Instance"
                    valid_candidates.sort(key=lambda x: x['dist'])
                    best_vis_candidate = valid_candidates[0]
                    print(f"   👀 Best Visual Option: {best_vis_candidate['dist']:.2f}m (Score {best_vis_candidate['score']:.2f})")
                
                # B. Get Map Candidate
                map_candidate_dist = float('inf')
                map_coords = None
                
                if self.cfg.use_semantic_map:
                    map_context = self.mapHandler.get_semantic_context(current_pose, goal)
                    if map_context.get("status") == "FOUND":
                        map_coords = map_context["target_coords"]
                        map_candidate_dist = math.sqrt((map_coords[0] - current_pose['x'])**2 + (map_coords[2] - current_pose['z'])**2)
                        print(f"   🗺️ Map Option: {map_candidate_dist:.2f}m")

                # --- DECISION TREE ---
                
                final_decision = None # "VISION", "MAP", or None
                
                # Case 1: No options
                if not best_vis_candidate and map_candidate_dist == float('inf'):
                    final_decision = None
                    
                # Case 2: Only Vision exists
                elif best_vis_candidate and map_candidate_dist == float('inf'):
                    final_decision = "VISION"
                    
                # Case 3: Only Map exists
                elif not best_vis_candidate and map_candidate_dist != float('inf'):
                    final_decision = "MAP"
                    
                # Case 4: Both exist -> Compare with "Reality Bonus"
                else:
                    # "Vision Bonus": We prefer vision if it's strictly closer OR roughly equal (within 0.5m)
                    # Logic: If VisionDist < MapDist + 0.5, take Vision.
                    if best_vis_candidate['dist'] < (map_candidate_dist + 0.5):
                        final_decision = "VISION"
                        print(f"   ⚖️  Comparison: Vision ({best_vis_candidate['dist']:.2f}m) beats Map ({map_candidate_dist:.2f}m)")
                    else:
                        final_decision = "MAP"
                        print(f"   ⚖️  Comparison: Map ({map_candidate_dist:.2f}m) is significantly closer than Vision ({best_vis_candidate['dist']:.2f}m)")

                # --- EXECUTE DECISION ---
                
                if final_decision == "VISION":
                    print(f"✅ DECISION: Switching to VISION_TRACKING.")
                    decision_reason = f"Init: Vision closer ({best_vis_candidate['dist']:.2f}m)"
                    self.state_mode = "VISION_TRACKING"
                    self.objectPerceptionTracker.lock_vision_target(best_vis_candidate['target'])
                    self.last_vision_coords = best_vis_candidate['coords']
                    action = "turn_right"
                    return action, decision_reason 

                elif final_decision == "MAP":
                    print(f"✅ DECISION: Switching to MAP_TRACKING.")
                    decision_reason = f"Init: Map closer ({map_candidate_dist:.2f}m)"
                    self.state_mode = "MAP_TRACKING"
                    self.current_target_coords = map_coords
                    action = "turn_right"
                    return action, decision_reason 

                else:
                    print("🤷 No valid targets found. Switching to VISION EXPLORATION.")
                    decision_reason = f"Init: Exploration)"
                    self.state_mode = "VISION_EXPLORATION"
                    action = "turn_right"
                    return action, decision_reason 

            # Continue spinning
            action = "turn_right"
            return action, decision_reason 

        # State MAP_TRACKING -> Follow coordinates retrieved from the semantic map
        if self.state_mode == "MAP_TRACKING":
            print("🎯 STATE MODE: MAP TRACKING")
            
            decision_reason = ("Tracking map")
            
            # Get Semantic Context from Map
            map_context = self.mapHandler.get_semantic_context(current_pose, goal)
            # allowed_actions = self._get_allowed_actions(lidar_blocked, map_context)
            # print(f"🔍 Map Context: {map_context} | Lidar Blocked: {lidar_blocked} | Allowed Actions: {allowed_actions}\n")
            print(f"🔍 Map Context: {map_context} | Lidar Blocked: {lidar_blocked}\n")
            
            floor_check = None
            
            if map_context.get("status") == "FOUND":
                self.current_target_coords = map_context["target_coords"]
                floor_check = self.mapHandler.floor_check(current_pose, self.current_target_coords)
                print(f"🛗 Floor Check: Goal Reachable = {floor_check}\n")
            else:
                self.state_mode = "VISION_EXPLORATION"
                decision_reason = "Wrong floor for map coordinate. Switching to exploration"
                
            if floor_check == False:
                print("⚠️ Goal is not on a reachable floor. Switching targets...\n")
                self.mapHandler.unlock_target()
                self.current_target_coords = None
                action = "turn_left" if random.random() > 0.5 else "turn_right"
            
            if self.current_target_coords:
                # STRATEGY A: INTELLIGENT NAVIGATION
                print(f"🗺️ Map Goal Found at {self.current_target_coords}. Engaging Auto-Pilot.\n")
        
        # State VISION_TRACKING -> Follow visual target if detected and ignore map coordinates
        if self.state_mode == "VISION_TRACKING":
            print("🎯 STATE MODE: VISION TRACKING")
            
            vision_coords = None
            
            # 1. Get fresh 3D coordinates from the tracker
            if vision_target != None:
                vision_coords = self.objectPerceptionTracker.get_3d_coordinates(
                    vision_target, 
                    depth_image_path, 
                    current_pose
                )
                
                self.target_lost_counter = 0
            
                # print(f"Vision coordinates: {vision_coords}")
            else:
                self.target_lost_counter += 1
            
            # Initialize our 'working' target
            # Default to the LAST known good visual coordinate (if any)
            vision_current_target_coords = getattr(self, "last_vision_coords", None)
            
            # If we have no history, fallback to the Map Target initially
            if vision_current_target_coords is None and vision_coords != None:
                vision_current_target_coords = vision_coords
                
            # print(f"VISION TARGET COORDS: {vision_current_target_coords} \n")
                
            rx, rz = current_pose['x'], current_pose['z']
            vx, vz = vision_current_target_coords[0], vision_current_target_coords[2]
            dist_to_vision = math.sqrt((vx - rx)**2 + (vz - rz)**2)
            
            if self.target_lost_counter > 3 and dist_to_vision > 2:
                self.state_mode = "INITIALIZATION"
                decision_reason = "Target lost & too far -> Re-init"
                action = "turn_right"
                return action, decision_reason

            should_update = False
            
            if vision_coords:
                # SANITY CHECK: Don't update if object is at the edge
                side = vision_target.get('side', 'center')
                score = vision_target.get('score', 0.0)
                
                # Update if Center & Good Score
                if side == 'center' and score > 0.6:
                    should_update = True
                    print("UPDATING VISUSAL COORDS \n")
                
                # OR if we have NO previous visual target yet
                elif getattr(self, "last_vision_coords", None) is None:
                    should_update = True

            if should_update:
                dist_change = 0
                # Compare NEW vision coords against OLD vision coords
                if hasattr(self, "last_vision_coords") and self.last_vision_coords:
                    dist_change = math.sqrt(
                        (vision_coords[0] - self.last_vision_coords[0])**2 + 
                        (vision_coords[2] - self.last_vision_coords[2])**2
                    )
                
                # Prevent jitter: Only update if change is plausible (< 3.0m)
                if dist_change < 3.0: 
                    print(f"📍 Visual Lock! Updating Goal to: {vision_coords}")
                    vision_current_target_coords = vision_coords
                    
                    # SAVE this as the new history
                    self.last_vision_coords = vision_coords
                else:
                    print(f"⚠️ Ignored visual jump of {dist_change:.2f}m (Sensor Noise?)")
            
            # 3. Drive to the (stable) visual target
            if vision_current_target_coords:
                self.current_target_coords = vision_current_target_coords

            else:
                print("⚠️ No valid target coordinates available. Scanning...")
                action = "turn_right"
        
        # State VISION_EXPLORATION -> Explore visually for the target
        if self.state_mode == "VISION_EXPLORATION":
            print("🎯 STATE MODE: VISION EXPLORATION")
            
            if self.exploration_coords:
                self.exploration_timer += 1
                
                # Wenn wir 40 Steps lang versuchen hinzukommen -> Gib auf.
                # Oder wenn der Planner sagt "Unreachable" (A* fail detection external handling)
                if self.exploration_timer > 30:
                    print("⌛ Waypoint Timeout (40 steps). Picking new point.")
                    self.exploration_coords = None
                    self.exploration_timer = 0
            
            # --- SAMPLING LOGIC ---
            if self.exploration_coords is None:
                print("🧭 Picking new random exploration waypoint...")
                
                new_point = self.planner.sample_valid_point(
                    current_pose, 
                    self.mapHandler, 
                    exploration_history=self.exploration_history,
                    min_dist=1.5, 
                    max_dist=6.0, 
                    history_avoid_radius=1.5 # Etwas konservativer
                )
                
                if new_point:
                    self.exploration_coords = new_point
                    self.exploration_timer = 0 # Reset Timer
                    
                    # HISTORY MANAGEMENT (Caller Side)
                    self.exploration_history.append(tuple(new_point))
                    
                    # Keep only last 30 points
                    if len(self.exploration_history) > 30:
                        self.exploration_history = self.exploration_history[-30:]
                        
                    print(f"✅ New Waypoint set: {new_point} (History len: {len(self.exploration_history)})")
                else:
                    print("❌ Sampling returned None. Forcing random turn.")
                    decision_reason = "No waypoint sampled. Random turn"
                    action = "turn_right"
                    return action, decision_reason 
            
            self.current_target_coords = self.exploration_coords
        
        if self.current_target_coords:
            action = self.planner.plan_action(
                    current_pose, 
                    self.current_target_coords, 
                    lidar_blocked, 
                    self.mapHandler,
                    current_step
                )
            
            if self.planner.astar_failed_counter > 5:
                self.mapHandler.unlock_target()
                self.objectPerceptionTracker.unlock_vision_target()
                self.exploration_coords = None
                decision_reason = "A* Failed. Switching to exploration"
                self.state_mode = "VISION_EXPLORATION"
            
            if action == "stop":
                self.target_history.append(tuple(self.current_target_coords))
                
                if self.state_mode == "MAP_TRACKING" or self.state_mode == "VISION_EXPLORATION":
                    print("❌ Goal NOT visually confirmed. Resuming exploration.\n")
                    
                    self.mapHandler.unlock_target()
                    self.objectPerceptionTracker.unlock_vision_target()
                    self.exploration_coords = None
                    action = "turn_right"
            
        else:
            # STRATEGY B: RANDOM EXPLORATION (Fallback)
            print("🔍 No Map Goal. Exploring randomly...\n")
            action = "move_forward" if random.random() > 0.2 else "turn_right"
            
            # Safety Override for Exploration
            if action == "move_forward" and lidar_blocked[0]:
                action = "turn_right" if random.random() > 0.5 else "turn_left"
        
        if self.logger:
            self.logger.log_perception(current_step, target_perception_prompt, target_perception_raw, target_perception_json, general_perception_prompt, general_perception_raw, rgb_image_path, self.objectPerceptionTracker.get_tracks())
            save_dir = os.path.join(self.cfg.data_path, self.scene_id, self.episode_number, "debug_view")
            os.makedirs(save_dir, exist_ok=True)
            tools.visualize_alignment(sim_instance, rgb_image_path, self.mapHandler.pcd_points, save_dir)
        
        print(f"➡️ Action Chosen: {action.upper()}\n{'-'*40}\n")
        
        self.state.last_action = action
        
        return action, decision_reason
    
    
    def get_action_high_level(self, rgb_image_path, depth_image_path, goal, current_pose, current_step, sim_instance=None):
        
        decision_reason = "Default exploration"
        
        # Update current robot state and check for collisions
        collision_proxy, moved_dist = self.state.update(current_pose, self.state.last_action)
        
        if self.state_mode != "INITIALIZATION" and self.state_mode != "RECOVERY":
            if moved_dist <= 0.10 and self.state.last_action == "move_forward":
                self.state.zero_movement_counter += 1
            else:
                self.state.zero_movement_counter = 0
                
            if collision_proxy:
                self.state.collision_counter += 1
            else:
                self.state.collision_counter = 0
        
        
        is_stuck = (self.state.stuck_counter >= 3 or self.state.zero_movement_counter >= 4 or self.state.collision_counter >= 3)
        
        if is_stuck and self.state_mode != "RECOVERY":
            print(f"🆘 STUCK DETECTED. Switching to RECOVERY.")
            decision_reason = "Stuck detected (Collision/No Move)"
            self.state_mode = "RECOVERY"
            self.state.recovery_steps = 0
            
            # Reset triggers immediately so we don't re-enter later
            self.state.zero_movement_counter = 0
            self.state.collision_counter = 0
            self.state.stuck_counter = 0
            
            # DECIDE ESCAPE DIRECTION ONCE (Deterministic Entry)
            # Check Lidar now to pick a side, then stick to it.
            is_blocked, obs_info = self.mapHandler.check_pcd_collision(current_pose, os.path.dirname(rgb_image_path))
            if isinstance(obs_info, tuple) and obs_info[0] > 0:
                # Obstacle on Right -> Escape Left
                self.state.recovery_escape_direction = "turn_left" 
                print("   -> Strategy: Obstacle on Right. Committing to LEFT escape.")
            else:
                # Obstacle on Left (or unknown) -> Escape Right
                self.state.recovery_escape_direction = "turn_right" 
                print("   -> Strategy: Obstacle on Left/Front. Committing to RIGHT escape.")

        # --- RECOVERY MODE EXECUTION ---
        if self.state_mode == "RECOVERY":
            print(f"🩹 RECOVERY SEQ: Step {self.state.recovery_steps}")
            self.state.recovery_steps += 1
            
            # --- STEP 1: SENSE SITUATION (With Short Memory) ---
            is_lidar_blocked, obs_info = self.mapHandler.check_pcd_collision(current_pose, os.path.dirname(rgb_image_path))
            
            # 1. Manage Memory
            # If we turned last step, old relative coordinates are invalid -> Clear Memory
            if "turn" in str(self.state.last_action):
                self.state.recovery_memory = []
            
            # Add current reading to memory if it's a valid hit
            if is_lidar_blocked and isinstance(obs_info, tuple):
                self.state.recovery_memory.append(obs_info)
            else:
                # If clear, append None or specific marker? 
                # Better: just don't append a "hit". 
                # But we want to 'age out' old hits, so we append 'None' representing clear space.
                self.state.recovery_memory.append(None)
                
            # Keep only last 3 frames
            if len(self.state.recovery_memory) > 3:
                self.state.recovery_memory.pop(0)

            # 2. Determine Blockage (The "Any" Rule)
            # Front is blocked if CURRENT frame says so, OR if recent frames said so (and we haven't turned)
            front_blocked = False
            
            # Iterate through memory (includes current frame if we just appended it)
            for detection in self.state.recovery_memory:
                if detection is not None:
                    obs_x, obs_z = detection
                    
                    # Precise Blockage Check (Width AND Depth)
                    is_center = abs(obs_x) < 0.35 
                    is_close = abs(obs_z) < 0.6 
                    
                    if is_center and is_close:
                        front_blocked = True
                        # If *any* recent frame confirms blockage, stop checking.
                        # This prevents "Sensor Flicker" from tricking us.
                        break
            
            if is_lidar_blocked and not front_blocked:
                 # Debug only if we have a current hit that we are ignoring
                 obs_x, obs_z = obs_info if isinstance(obs_info, tuple) else (0,0)
                 print(f"   -> Lidar hit at X={obs_x:.2f}/Z={obs_z:.2f}, but deemed passable.")

            # --- STEP 2: DECIDE IF FREE ---
            if self.state.recovery_steps > 1:
                if moved_dist > 0.15 and not front_blocked and not collision_proxy:
                    print("✅ FREEDOM! Agent is free. Resuming mission.")
                    
                    # 1. Reset counters
                    self.state.recovery_steps = 0
                    self.state.stuck_counter = 0
                    
                    # 2. Clear Targets (Brain Wipe)
                    self.current_target_coords = None
                    self.exploration_coords = None
                    self.mapHandler.unlock_target()
                    self.objectPerceptionTracker.unlock_vision_target()
                    
                    # 3. Clear Stale Vision Data
                    self.last_vision_coords = None
                    if hasattr(self, 'scan_candidates'):
                        self.scan_candidates = {}
                    
                    # 4. Stabilize
                    self.state_mode = "INITIALIZATION"
                    decision_reason = "Recovery Success: Freed"
                    return "turn_right", decision_reason

            # --- STEP 5: HARD LIMIT ---
            if self.state.recovery_steps > 20:
                print("💀 RECOVERY FAILED. Robot is wedged. Ending episode.")
                decision_reason = "Recovery failed (Timeout)"
                return "stop", decision_reason

            # --- DETERMINISTIC SEQUENCE ---
            step = self.state.recovery_steps
            escape_turn = self.state.recovery_escape_direction
            
            # Crash Detection: Grinding (no move) OR Hard Bump
            just_crashed = (self.state.last_action == "move_forward") and (collision_proxy or moved_dist < 0.05)

            if just_crashed:
                print("   ⚠️ Crash/Stall detected during recovery move.")

            # SEQUENCE LOGIC
            if step <= 2:
                action = escape_turn
                decision_reason = f"Recovery Init: Breaking contact ({step}/2)"
                
            elif step == 3:
                # Try to move, BUT only if front is actually clear AND we didn't just stall
                if not front_blocked and not just_crashed:
                    action = "move_forward"
                    decision_reason = "Recovery: Path clear, attempting escape"
                else:
                    action = escape_turn
                    decision_reason = "Recovery: Front blocked/crashed, skipping move"

            elif step == 4:
                action = escape_turn
                decision_reason = "Recovery: Re-orienting"
                
            elif step == 5:
                # Second move attempt. BE STRICT.
                if just_crashed or front_blocked:
                    action = escape_turn
                    decision_reason = "Recovery: Anti-Spam (Stall detected), forcing turn"
                else:
                    action = "move_forward"
                    decision_reason = "Recovery: Attempting move again"
            
            # --- ESCALATION (Smart Wander) ---
            else:
                # FIX B: Re-evaluate Strategy at Step 10
                # Maybe we turned enough that the wall is now on the OTHER side?
                if step == 10 and is_lidar_blocked and isinstance(obs_info, tuple):
                    obs_x, _ = obs_info
                    # Recalculate best turn: If obs is on right (>0), turn left.
                    new_strategy = "turn_left" if obs_x > 0 else "turn_right"
                    
                    if new_strategy != self.state.recovery_escape_direction:
                        print(f"   🔄 [Escalation] Situation changed (X={obs_x:.2f}). Switching strategy to {new_strategy}.")
                        self.state.recovery_escape_direction = new_strategy
                        escape_turn = new_strategy # Apply immediately

                if front_blocked or just_crashed:
                    # Toggle direction occasionally (every 5 steps) to avoid circles
                    # BUT respect the re-evaluated direction from Step 10
                    if step % 5 == 0 and step != 10:
                        action = "turn_left" if escape_turn == "turn_right" else "turn_right"
                        decision_reason = "Escalation: Inverting turn direction"
                    else:
                        action = escape_turn
                        decision_reason = "Escalation: Scanning for space"
                else:
                    action = "move_forward"
                    decision_reason = "Escalation: Charging forward"

            self.state.last_action = action
            return action, decision_reason
        
        # 1. Update State
        print(f"🧠 Agent State | Moved: {moved_dist:.3f}m | StuckCount: {self.state.stuck_counter} | OscillationScore: {self.state.oscillation_score} \n")
            
        # Check blockade infront of the robot
        lidar_blocked = self.mapHandler.check_pcd_collision(current_pose, os.path.dirname(rgb_image_path))
        
        # General Perception 
        general_perception_prompt = tools.create_general_perception_prompt()
        general_perception_raw = self._generate(rgb_image_path, general_perception_prompt)
        general_perception_json = tools.parse_json_output(general_perception_raw)
        
        # Extract labels
        found_objects = [obj.get("label", "").lower() for obj in general_perception_json.get("objects", [])]
        print(f"🧪 General Scan Found: {found_objects}")
        
        # --- STEP 2: CONDITIONAL TARGET CHECK ---
        is_goal_visible = False
        
        # The Check: Is the target part of the general perception answer?
        goal_key = goal.lower().replace("find the ", "").strip()
        possible_match = any(goal_key in label for label in found_objects)
        
        vision_target = None
        target_perception_prompt = ""
        target_perception_raw = ""
        target_perception_json = {}

        if possible_match:
            print(f"🎯 Goal '{goal}' detected in general scan! Verifying details...\n")
            
            # Run the target seacrhing prompt
            target_perception_prompt = tools.create_target_perception_prompt(goal)
            target_perception_raw = self._generate(rgb_image_path, target_perception_prompt)
            target_perception_json = tools.parse_json_output(target_perception_raw)
            is_goal_visible = target_perception_json.get("goal_visible", False)
        
            # Track detections
            scaled_detection = tools.scale_bounding_box(target_perception_json.get("bbox", [0,0,0,0]), img_width=self.IMG_W, img_height=self.IMG_H)       
            scaled_detection = {
                "bbox": scaled_detection,
                "confidence": target_perception_json.get("confidence", "low")
            }
        
            self.objectPerceptionTracker.update(scaled_detection, img_size=(self.IMG_H, self.IMG_W))
            vision_target = self.objectPerceptionTracker.get_best_target()

            if vision_target:
                print(f"🎯 PERCEPTION TRACKER: {vision_target['status'].upper()} (Score: {vision_target['score']}) | Side: {vision_target['side']} | ID: {vision_target['id']}\n")

                if vision_target['status'] == "high" and vision_target['confirmed'] and (self.state_mode == "MAP_TRACKING" or self.state_mode == "VISION_EXPLORATION") :
                    self.state_mode = "VISION_TRACKING"
                    self.objectPerceptionTracker.lock_vision_target(vision_target)

            else:
                print("👀 PERCEPTION TRACKER: Searching...\n")
        
        else:
            print(f"⏩ Goal '{goal}' NOT seen in general scan. Skipping detailed check.\n")
        
        # State INTIALIZATION -> Make 360 turn to scan environment
        # State INITIALIZATION -> Make 360 turn to scan environment
        if self.state_mode == "INITIALIZATION":
            print("🎯 STATE MODE: INITIALIZATION")
            
            # 1. RESET CANDIDATES ON START
            # Ensure we start with a clean slate at the beginning of the spin
            if self.initial_turn == 0:
                self.scan_candidates = {} # Use Dict for easy ID deduplication
                print("   ✨ Started new scan sequence. Candidates cleared.")

            # 2. COLLECT & DEDUPLICATE CANDIDATES
            # Only consider "decent" detections to avoid storing garbage
            if vision_target and vision_target.get('score', 0) > 0.6:
                obj_id = vision_target.get('id', 'unknown')
                
                # Calculate fresh 3D coordinates
                temp_coords = self.objectPerceptionTracker.get_3d_coordinates(
                    vision_target, depth_image_path, current_pose
                )
                
                if temp_coords:
                    dist = math.sqrt((temp_coords[0] - current_pose['x'])**2 + (temp_coords[2] - current_pose['z'])**2)
                    
                    # DEDUPLICATION LOGIC:
                    # If this ID is new, OR if this new detection has a better score than the old one, store it.
                    current_best = self.scan_candidates.get(obj_id)
                    if current_best is None or vision_target['score'] > current_best['score']:
                        self.scan_candidates[obj_id] = {
                            'target': vision_target,
                            'coords': temp_coords,
                            'score': vision_target['score'],
                            'dist': dist
                        }
                        print(f"   📝 Updated Candidate {obj_id}: Score {vision_target['score']:.2f} at {dist:.2f}m")

            # 3. INCREMENT TURN
            self.initial_turn += 15
            
            # 4. END OF SPIN: DECISION LOGIC
            if self.initial_turn > 345:    
                print("🔄 Scan Complete. Evaluating targets (Distance Priority)...")
                
                # --- PREPARE DATA ---
                
                # A. Get Best Visual Candidate (Closest among High Confidence)
                best_vis_candidate = None
                
                # Convert dict to list
                all_candidates = list(self.scan_candidates.values())
                # Filter: strictly enforce high confidence threshold
                valid_candidates = [c for c in all_candidates if c['score'] > 0.6]
                
                if valid_candidates:
                    # Sort by DISTANCE (ascending) -> "Closest Instance"
                    valid_candidates.sort(key=lambda x: x['dist'])
                    best_vis_candidate = valid_candidates[0]
                    print(f"   👀 Best Visual Option: {best_vis_candidate['dist']:.2f}m (Score {best_vis_candidate['score']:.2f})")
                
                # B. Get Map Candidate
                map_candidate_dist = float('inf')
                map_coords = None
                
                if self.cfg.use_semantic_map:
                    map_context = self.mapHandler.get_semantic_context(current_pose, goal)
                    if map_context.get("status") == "FOUND":
                        map_coords = map_context["target_coords"]
                        map_candidate_dist = math.sqrt((map_coords[0] - current_pose['x'])**2 + (map_coords[2] - current_pose['z'])**2)
                        print(f"   🗺️ Map Option: {map_candidate_dist:.2f}m")

                # --- DECISION TREE ---
                
                final_decision = None # "VISION", "MAP", or None
                
                # Case 1: No options
                if not best_vis_candidate and map_candidate_dist == float('inf'):
                    final_decision = None
                    
                # Case 2: Only Vision exists
                elif best_vis_candidate and map_candidate_dist == float('inf'):
                    final_decision = "VISION"
                    
                # Case 3: Only Map exists
                elif not best_vis_candidate and map_candidate_dist != float('inf'):
                    final_decision = "MAP"
                    
                # Case 4: Both exist -> Compare with "Reality Bonus"
                else:
                    # "Vision Bonus": We prefer vision if it's strictly closer OR roughly equal (within 0.5m)
                    # Logic: If VisionDist < MapDist + 0.5, take Vision.
                    if best_vis_candidate['dist'] < (map_candidate_dist + 0.5):
                        final_decision = "VISION"
                        print(f"   ⚖️  Comparison: Vision ({best_vis_candidate['dist']:.2f}m) beats Map ({map_candidate_dist:.2f}m)")
                    else:
                        final_decision = "MAP"
                        print(f"   ⚖️  Comparison: Map ({map_candidate_dist:.2f}m) is significantly closer than Vision ({best_vis_candidate['dist']:.2f}m)")

                # --- EXECUTE DECISION ---
                
                if final_decision == "VISION":
                    print(f"✅ DECISION: Switching to VISION_TRACKING.")
                    decision_reason = f"Init: Vision closer ({best_vis_candidate['dist']:.2f}m)"
                    self.state_mode = "VISION_TRACKING"
                    self.objectPerceptionTracker.lock_vision_target(best_vis_candidate['target'])
                    self.last_vision_coords = best_vis_candidate['coords']
                    action = "turn_right"
                    return action, decision_reason 

                elif final_decision == "MAP":
                    print(f"✅ DECISION: Switching to MAP_TRACKING.")
                    decision_reason = f"Init: Map closer ({map_candidate_dist:.2f}m)"
                    self.state_mode = "MAP_TRACKING"
                    self.current_target_coords = map_coords
                    action = "turn_right"
                    return action, decision_reason 

                else:
                    print("🤷 No valid targets found. Switching to VISION EXPLORATION.")
                    decision_reason = f"Init: Exploration)"
                    self.state_mode = "VISION_EXPLORATION"
                    action = "turn_right"
                    return action, decision_reason 

            # Continue spinning
            action = "turn_right"
            return action, decision_reason 

        # State MAP_TRACKING -> Follow coordinates retrieved from the semantic map
        if self.state_mode == "MAP_TRACKING":
            print("🎯 STATE MODE: MAP TRACKING")
            
            decision_reason = ("Tracking map")
            
            # Get Semantic Context from Map
            map_context = self.mapHandler.get_semantic_context(current_pose, goal)
            # allowed_actions = self._get_allowed_actions(lidar_blocked, map_context)
            # print(f"🔍 Map Context: {map_context} | Lidar Blocked: {lidar_blocked} | Allowed Actions: {allowed_actions}\n")
            print(f"🔍 Map Context: {map_context} | Lidar Blocked: {lidar_blocked}\n")
            
            floor_check = None
            
            if map_context.get("status") == "FOUND":
                self.current_target_coords = map_context["target_coords"]
                floor_check = self.mapHandler.floor_check(current_pose, self.current_target_coords)
                print(f"🛗 Floor Check: Goal Reachable = {floor_check}\n")
            else:
                self.state_mode = "VISION_EXPLORATION"
                decision_reason = "Wrong floor for map coordinate. Switching to exploration"
                
            if floor_check == False:
                print("⚠️ Goal is not on a reachable floor. Switching targets...\n")
                self.mapHandler.unlock_target()
                self.current_target_coords = None
                action = "turn_left" if random.random() > 0.5 else "turn_right"
            
            if self.current_target_coords:
                # STRATEGY A: INTELLIGENT NAVIGATION
                print(f"🗺️ Map Goal Found at {self.current_target_coords}. Engaging Auto-Pilot.\n")
        
        # State VISION_TRACKING -> Follow visual target if detected and ignore map coordinates
        if self.state_mode == "VISION_TRACKING":
            print("🎯 STATE MODE: VISION TRACKING")
            
            vision_coords = None
            
            # 1. Get fresh 3D coordinates from the tracker
            if vision_target != None:
                vision_coords = self.objectPerceptionTracker.get_3d_coordinates(
                    vision_target, 
                    depth_image_path, 
                    current_pose
                )
                
                self.target_lost_counter = 0
            
                # print(f"Vision coordinates: {vision_coords}")
            else:
                self.target_lost_counter += 1
            
            # Initialize our 'working' target
            # Default to the LAST known good visual coordinate (if any)
            vision_current_target_coords = getattr(self, "last_vision_coords", None)
            
            # If we have no history, fallback to the Map Target initially
            if vision_current_target_coords is None and vision_coords != None:
                vision_current_target_coords = vision_coords
                
            # print(f"VISION TARGET COORDS: {vision_current_target_coords} \n")
                
            rx, rz = current_pose['x'], current_pose['z']
            vx, vz = vision_current_target_coords[0], vision_current_target_coords[2]
            dist_to_vision = math.sqrt((vx - rx)**2 + (vz - rz)**2)
            
            if self.target_lost_counter > 3 and dist_to_vision > 2:
                self.state_mode = "INITIALIZATION"
                decision_reason = "Target lost & too far -> Re-init"
                action = "turn_right"
                return action, decision_reason

            should_update = False
            
            if vision_coords:
                # SANITY CHECK: Don't update if object is at the edge
                side = vision_target.get('side', 'center')
                score = vision_target.get('score', 0.0)
                
                # Update if Center & Good Score
                if side == 'center' and score > 0.6:
                    should_update = True
                    print("UPDATING VISUSAL COORDS \n")
                
                # OR if we have NO previous visual target yet
                elif getattr(self, "last_vision_coords", None) is None:
                    should_update = True

            if should_update:
                dist_change = 0
                # Compare NEW vision coords against OLD vision coords
                if hasattr(self, "last_vision_coords") and self.last_vision_coords:
                    dist_change = math.sqrt(
                        (vision_coords[0] - self.last_vision_coords[0])**2 + 
                        (vision_coords[2] - self.last_vision_coords[2])**2
                    )
                
                # Prevent jitter: Only update if change is plausible (< 3.0m)
                if dist_change < 3.0: 
                    print(f"📍 Visual Lock! Updating Goal to: {vision_coords}")
                    vision_current_target_coords = vision_coords
                    
                    # SAVE this as the new history
                    self.last_vision_coords = vision_coords
                else:
                    print(f"⚠️ Ignored visual jump of {dist_change:.2f}m (Sensor Noise?)")
            
            # 3. Drive to the (stable) visual target
            if vision_current_target_coords:
                self.current_target_coords = vision_current_target_coords

            else:
                print("⚠️ No valid target coordinates available. Scanning...")
                action = "turn_right"
        
        # State VISION_EXPLORATION -> Explore visually for the target
        if self.state_mode == "VISION_EXPLORATION":
            print("🎯 STATE MODE: VISION EXPLORATION")
            
            if self.exploration_coords:
                self.exploration_timer += 1
                
                # Wenn wir 40 Steps lang versuchen hinzukommen -> Gib auf.
                # Oder wenn der Planner sagt "Unreachable" (A* fail detection external handling)
                if self.exploration_timer > 30:
                    print("⌛ Waypoint Timeout (40 steps). Picking new point.")
                    self.exploration_coords = None
                    self.exploration_timer = 0
            
            # --- SAMPLING LOGIC ---
            if self.exploration_coords is None:
                print("🧭 Picking new random exploration waypoint...")
                
                new_point = self.planner.sample_valid_point(
                    current_pose, 
                    self.mapHandler, 
                    exploration_history=self.exploration_history,
                    min_dist=1.5, 
                    max_dist=6.0, 
                    history_avoid_radius=1.5 # Etwas konservativer
                )
                
                if new_point:
                    self.exploration_coords = new_point
                    self.exploration_timer = 0 # Reset Timer
                    
                    # HISTORY MANAGEMENT (Caller Side)
                    self.exploration_history.append(tuple(new_point))
                    
                    # Keep only last 30 points
                    if len(self.exploration_history) > 30:
                        self.exploration_history = self.exploration_history[-30:]
                        
                    print(f"✅ New Waypoint set: {new_point} (History len: {len(self.exploration_history)})")
                else:
                    print("❌ Sampling returned None. Forcing random turn.")
                    decision_reason = "No waypoint sampled. Random turn"
                    action = "turn_right"
                    return action, decision_reason 
            
            self.current_target_coords = self.exploration_coords
        
        if self.current_target_coords:
            action = self.planner.plan_action(
                    current_pose, 
                    self.current_target_coords, 
                    lidar_blocked, 
                    self.mapHandler,
                    current_step
                )
            
            if self.planner.astar_failed_counter > 5:
                self.mapHandler.unlock_target()
                self.objectPerceptionTracker.unlock_vision_target()
                self.exploration_coords = None
                decision_reason = "A* Failed. Switching to exploration"
                self.state_mode = "VISION_EXPLORATION"
            
            if action == "stop":
                self.target_history.append(tuple(self.current_target_coords))
                
                if self.state_mode == "MAP_TRACKING" or self.state_mode == "VISION_EXPLORATION":
                    print("❌ Goal NOT visually confirmed. Resuming exploration.\n")
                    
                    self.mapHandler.unlock_target()
                    self.objectPerceptionTracker.unlock_vision_target()
                    self.exploration_coords = None
                    action = "turn_right"
            
        else:
            # STRATEGY B: RANDOM EXPLORATION (Fallback)
            print("🔍 No Map Goal. Exploring randomly...\n")
            action = "move_forward" if random.random() > 0.2 else "turn_right"
            
            # Safety Override for Exploration
            if action == "move_forward" and lidar_blocked[0]:
                action = "turn_right" if random.random() > 0.5 else "turn_left"
        
        if self.logger:
            self.logger.log_perception(current_step, target_perception_prompt, target_perception_raw, target_perception_json, general_perception_prompt, general_perception_raw, rgb_image_path, self.objectPerceptionTracker.get_tracks())
            save_dir = os.path.join(self.cfg.data_path, self.scene_id, self.episode_number, "debug_view")
            os.makedirs(save_dir, exist_ok=True)
            tools.visualize_alignment(sim_instance, rgb_image_path, self.mapHandler.pcd_points, save_dir)
        
        print(f"➡️ Action Chosen: {action.upper()}\n{'-'*40}\n")
        
        self.state.last_action = action
        
        return action, decision_reason