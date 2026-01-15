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
        
        self.initial_turn = 0
        
        self.stop_reason = None
        
        self.verification_sequence = 0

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
    
    def get_recovery_failure(self):
        return self.stop_reason
    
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

    def get_action(self, rgb_image_path, depth_image_path, goal, current_pose, current_step, sim_instance=None):
        
        # Update current robot state and check for collisions
        collision_proxy, moved_dist = self.state.update(current_pose, self.state.last_action)
        
        if self.state_mode != "INITIALIZATION" and self.state_mode != "RECOVERY":
            if moved_dist <= 0.15 and self.state.last_action == "move_forward":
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
            self.state_mode = "RECOVERY"
            self.state.recovery_steps = 0
            
            # Reset triggers immediately so we don't re-enter later
            self.state.zero_movement_counter = 0
            self.state.collision_counter = 0
            self.state.stuck_counter = 0
            
            # DECIDE ESCAPE DIRECTION ONCE (Deterministic Entry)
            # Check Lidar now to pick a side, then stick to it.
            is_blocked, obs_info = self.mapHandler.check_pcd_collision(current_pose)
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
            
            # --- STEP 1: SENSE SITUATION ---
            is_lidar_blocked, _ = self.mapHandler.check_pcd_collision(current_pose)
            
            # --- STEP 2: DECIDE IF FREE ---
            # Freedom = Moved > 0.15m AND Path Clear AND No Bump
            # We wait until step 2 to allow the 'moved_dist' to reflect a recovery action
            if self.state.recovery_steps > 1:
                if moved_dist > 0.15 and not is_lidar_blocked and not collision_proxy:
                    print("✅ FREEDOM! Agent is free. Resuming mission.")
                    
                    # --- STEP 6: PREVENT IMMEDIATE RE-STICKING ---
                    # 1. Reset counters
                    self.state.recovery_steps = 0
                    self.state.stuck_counter = 0
                    
                    # 2. Clear Targets (Crucial: Don't go back to the trap)
                    self.current_target_coords = None
                    self.exploration_coords = None
                    self.mapHandler.unlock_target()
                    self.objectPerceptionTracker.unlock_vision_target()
                    
                    # 3. Force mode switch to something safe
                    self.state_mode = "INITIALIZATION"
                    return "turn_right"

            # --- STEP 5: HARD LIMIT ---
            if self.state.recovery_steps > 15:
                print("💀 RECOVERY FAILED. Robot is wedged. Ending episode.")
                return "stop"

            # --- STEP 3 & 4: DETERMINISTIC SEQUENCE ---
            # Sequence: Turn -> Turn -> Move -> Turn -> Move -> (Escalation)
            
            step = self.state.recovery_steps
            escape_turn = self.state.recovery_escape_direction # 'turn_left' or 'turn_right'
            
            if step == 1:
                action = escape_turn # Turn away
                print(f"   -> [Seq 1] Turning away ({escape_turn}).")
                
            elif step == 2:
                action = escape_turn # Turn MORE (create big heading change)
                print(f"   -> [Seq 2] Turning more ({escape_turn}).")
                
            elif step == 3:
                action = "move_forward" # Try to translate
                print("   -> [Seq 3] Attempting move.")
                
            elif step == 4:
                # If move failed (we are still here), turn again
                action = escape_turn 
                print(f"   -> [Seq 4] Move likely failed. Turning again ({escape_turn}).")
                
            elif step == 5:
                action = "move_forward" # Try to move again
                print("   -> [Seq 5] Attempting move again.")
            
            # --- ESCALATION (Steps 6+) ---
            # If we are still here, the gentle sequence failed. 
            # Force a "Spin and Drive" to dislodge.
            elif step % 2 == 0:
                action = escape_turn # Spin
                print("   -> [Escalation] Forcing Turn.")
            else:
                action = "move_forward" # Drive
                print("   -> [Escalation] Forcing Move.")

            self.state.last_action = action
            return action
        
        # 1. Update State
        print(f"🧠 Agent State | Moved: {moved_dist:.3f}m | StuckCount: {self.state.stuck_counter} | OscillationScore: {self.state.oscillation_score} \n")
            
        # Check blockade infront of the robot
        lidar_blocked = self.mapHandler.check_pcd_collision(current_pose)
        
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

                if vision_target['status'] == "high" and vision_target['confirmed']:
                    self.state_mode = "VISION_TRACKING"
                    self.objectPerceptionTracker.lock_vision_target(vision_target)

            else:
                print("👀 PERCEPTION TRACKER: Searching...\n")
        
        else:
            print(f"⏩ Goal '{goal}' NOT seen in general scan. Skipping detailed check.\n")
        
        # State INTIALIZATION -> Make 360 turn to scan environment
        if self.state_mode == "INITIALIZATION":
            print("🎯 STATE MODE: INITIALIZATION \n")
            action = "turn_right"
            self.initial_turn += 15
            
            if vision_target and vision_target.get('score', 0) > 0.65:
                print(f"✅ CONFIRMED during wiggle! Score {vision_target['score']:.2f}. Locking.")
                self.state_mode = "VISION_TRACKING"
                self.objectPerceptionTracker.lock_vision_target(vision_target)
                self.verification_sequence = 0
            
            if self.verification_sequence == 1:
                self.verification_sequence = 0
                return "turn_right"
            
            if vision_target and vision_target.get('score', 0) > 0.35:
                print(f"👀 Distracted! Stopping spin for hint ({vision_target['score']:.2f}).")
                self.verification_sequence = 1
                return "turn_left"
            
            if self.initial_turn > 345:    
                
                print("Switching state mode \n")
                
                if self.cfg.use_semantic_map:
                    print("Switching to map_tracking \n")
                    self.state_mode = "MAP_TRACKING"
                else:
                    print("Switching to vision exploration \n")
                    self.state_mode = "VISION_EXPLORATION"
            return action

        # State MAP_TRACKING -> Follow coordinates retrieved from the semantic map
        if self.state_mode == "MAP_TRACKING":
            print("🎯 STATE MODE: MAP TRACKING")
            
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
                
            if not floor_check:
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
            
                print(f"Vision coordinates: {vision_coords}")
            
            # Initialize our 'working' target
            # Default to the LAST known good visual coordinate (if any)
            vision_current_target_coords = getattr(self, "last_vision_coords", None)
            
            # If we have no history, fallback to the Map Target initially
            if vision_current_target_coords is None:
                vision_current_target_coords = self.current_target_coords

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
            
            if self.exploration_coords is None:
                print("🧭 Picking new random exploration waypoint...")
                # Ask GridPlanner for a random valid floor point
                self.exploration_coords = self.planner.sample_valid_point(
                    current_pose, 
                    self.mapHandler, 
                    min_dist=2.0, 
                    max_dist=6.0
                )
                
                print(f"Exploration coords: {self.exploration_coords}")
                
            self.current_target_coords = self.exploration_coords
        
        if self.current_target_coords:
            action = self.planner.plan_action(
                    current_pose, 
                    self.current_target_coords, 
                    lidar_blocked, 
                    self.mapHandler,
                    current_step
                )
            
            if self.planner.astar_failed_counter > 10:
                self.state_mode = "VISION_EXPLORATION"
            
            if action == "stop":
                self.target_history.append(tuple(self.current_target_coords))
                
                if self.state_mode == "MAP_TRACKING":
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
        
        return action