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
from collections import deque
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower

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
        self.is_oscillating = False
        
        self.recovery_memory = []
        
        self.trigger_event = None
        self.trigger_event_history = []
        
        # Progress Tracking
        self.last_dist_to_goal = 99.9
        self.bad_progress_counter = 0
        self.failure_reason = "timeout"
        
        self.confirmation_step = 0
        self.confirmation_aligned = False
        self.align_target = None
        
        self.goal_reached = False  
        
        self.follower = None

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
    def __init__(self, agent_config):
        
        self.cfg = agent_config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load the model
        self._load_model()
        
    def setup_episode(self, agent_config, scene_id, episode_number, sim_instance):
        # self.cfg = agent_config
        # self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.state = AgentState()
        self.state_mode = "INITIALIZATION"  # Options: INTIALIZATION, MAP_TRACKING, VISION_TRACKING, VISION_EXPLORATION, VISION_CONFIRMATION, RECOVERY
        self.state.trigger_event = "Start of Episode"
        self.state.trigger_event_history.append(self.state.trigger_event)
        
        self.scene_id = scene_id
        self.episode_number = episode_number
        
        self.objectPerceptionTracker = tracker.PerceptionTracker()
        self.IMG_W = self.cfg.habitatImage.imageWidth
        self.IMG_H = self.cfg.habitatImage.imageHeight
        
        self.mapHandler = tools.DualMapHandler(sim_instance=sim_instance, dualmap_root=self.cfg.dualmap_dir)
        self.logger = tools.DebugLogger(os.path.join(self.cfg.data_path, self.scene_id, self.episode_number))
        self.planner = tools.GridPlanner(os.path.join(self.cfg.data_path, self.scene_id, self.episode_number, "debug_planner"))
        
        self.state.follower = ShortestPathFollower(sim_instance, goal_radius=0.5, return_one_hot=False)
        
        # Load the map
        self.mapHandler.load_map(self.scene_id)
        
        use_ground_truth = self.cfg.useGroundTruthGrid
        
        if use_ground_truth:
            self.mapHandler.load_ground_truth_map(self.scene_id)
        
        self.sim_instance = sim_instance
        
        # Goal coordinates
        # self.map_target_coords = None
        self.last_vision_coords = None
        self.exploration_coords = None
        self.current_target_coords = None
        self.current_object_center = None
        
        self.target_history = []
        self.exploration_history = []
        self.exploration_timer = 0

        self.target_lost_counter = 0
        self.goal_visible_hits = 0
        
        # State Counters
        self.state_counter_initialization = 0
        self.state_counter_map_tracking = 0
        self.state_counter_vision_tracking = 0
        self.state_counter_recovery = 0
        self.state_counter_vision_exploration = 0
        self.state_counter_vision_confirmation = 0
        self.state_switch_counter = 0
        self.sampling_failure_count = 0
        
        self.recovery_success_counter = 0
        self.recovery_failure_counter = 0
        self.stuck_event_counter = 0
        
        self.scan_candidates = {}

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
    
    def get_internal_metrics(self):
        return {
            "current_state": self.state_mode,
            "stuck_counter": self.state.stuck_counter,
            "stuck_events": self.stuck_event_counter,
            "recovery_successes": self.recovery_success_counter,
            "recovery_failures": self.recovery_failure_counter,
            "failure_reason": self.state.failure_reason,
            "Steps_in_initialization": self.state_counter_initialization,
            "Steps_in_map_tracking": self.state_counter_map_tracking,
            "Steps_in_vision_tracking": self.state_counter_vision_tracking,
            "Steps_in_vision_confirmation": self.state_counter_vision_confirmation,
            "Steps_in_recovery": self.state_counter_recovery,
            "Steps_in_vision_exploration": self.state_counter_vision_exploration,
            "State_switches": self.state_switch_counter,
            "State_switch_triggers": self.state.trigger_event_history,
            "A-Star_failures": self.planner.astar_failed_counter,
            "Vision_candidate_switches": len(self.scan_candidates),
            "Map_candidate_switches": len(self.mapHandler.checked_candidates),
            "Sampling_failures": self.sampling_failure_count
        }
        
    def reset_internal_metrics(self):
        self.state_mode = "INITIALIZATION"
        self.state.stuck_counter = 0
        self.stuck_event_counter = 0
        self.recovery_success_counter = 0   
        self.recovery_failure_counter = 0
        self.state.failure_reason = ""
        self.state_counter_initialization = 0
        self.state_counter_map_tracking = 0
        self.state_counter_vision_tracking = 0
        self.state_counter_vision_confirmation = 0
        self.state_counter_recovery = 0
        self.state_counter_vision_exploration = 0
        self.state_switch_counter = 0
        self.state.trigger_event_history = []
        self.planner.astar_failed_counter = 0
        self.scan_candidates = {}
        self.mapHandler.checked_candidates = []
        self.last_vision_coords = None
        self.exploration_coords = None
        self.current_target_coords = None
        self.current_object_center = None
        self.target_history = []
        self.exploration_history = []
        self.exploration_timer = 0
        self.target_lost_counter = 0
        self.goal_visible_hits = 0
        self.sampling_failure_count = 0
    
    def get_last_agent_state(self):
        return self.state_mode

    def save_thesis_map(self, path_history, output_dir, sim_instance, target_category, episode=None):
        """
        Generates a High-Resolution Thesis Map.
        - Bright Cyan Targets for visibility.
        - Dynamic Episode Title.
        - 600 DPI for thesis quality.
        """
        print(f"\n🎨 Generating Clean Thesis Map for '{target_category}'...")
        
        if not path_history: return

        # 1. Determine Floor
        avg_y = sum(p[1] for p in path_history) / len(path_history)
        best_floor_idx = 0
        min_diff = float('inf')
        
        # Access mapHandler safely
        handler = getattr(self, 'mapHandler', self) if hasattr(self, 'mapHandler') else self
        
        for idx, data in handler.floor_grids.items():
            diff = abs(avg_y - data['height'])
            if diff < min_diff:
                min_diff = diff
                best_floor_idx = idx
        
        print(f"   🏢 Detected Floor: {best_floor_idx} (Robot Y={avg_y:.2f}m)")
        grid_data = handler.floor_grids.get(best_floor_idx)
        if not grid_data: return

        grid = grid_data['grid'] 
        ox, oz = grid_data['origin_x'], grid_data['origin_z']
        res = grid_data['resolution']
        h, w = grid.shape
        
        # 2. Setup Matplotlib (High Res)
        fig, ax = plt.subplots(figsize=(12, 12), dpi=600) # Increased size and DPI
        
        # Background: Walls (Dark Grey), Free Space (White)
        map_display = np.ones((h, w, 3), dtype=np.float32)
        mask = grid == 1
        map_display[mask] = [0.3, 0.3, 0.3] # Dark Grey Walls
        
        ax.imshow(map_display, origin='upper')

        # 3. DRAW PATH
        path_x = []
        path_y = []
        for wx, wy, wz in path_history:
            gx = (wx - ox) / res
            gy = (wz - oz) / res
            path_x.append(gx)
            path_y.append(gy)
            
        # Draw Line (Deep Blue)
        ax.plot(path_x, path_y, color='#0055AA', linewidth=3.5, label='Robot Path', alpha=0.9, zorder=5)
        
        # 4. DRAW NAV TARGETS (Bright Cyan & Bigger)
        if hasattr(self, 'target_history') and self.target_history:
            tx_list, ty_list = [], []
            for target in self.target_history:
                tx, ty, tz = target
                # Only draw targets on the current floor (+/- 1.5m)
                if abs(ty - grid_data['height']) < 1.5:
                    tgx = (tx - ox) / res
                    tgy = (tz - oz) / res
                    tx_list.append(tgx)
                    ty_list.append(tgy)
            
            # Plot all nav targets as Bright Cyan 'x's
            if tx_list:
                ax.scatter(tx_list, ty_list, 
                           color='#00FFFF',   # Cyan
                           marker='x', 
                           s=150,             # Much bigger size
                           linewidth=3.0,     # Thicker lines
                           label='Nav Decisions', 
                           zorder=6,          # Above path
                           alpha=1.0)

        # 5. DRAW START & END
        # Start (Green Circle)
        ax.scatter(path_x[0], path_y[0], 
                   color='#00FF00', s=250, zorder=7, 
                   edgecolors='black', linewidth=2, label='Start')
        
        # End (Magenta X)
        ax.scatter(path_x[-1], path_y[-1], 
                   color='#FF00FF', marker='X', s=300, zorder=7, 
                   edgecolors='black', linewidth=2, label='End Position')

        # 6. Formatting & Title
        clean_target = target_category.lower().replace("find the ", "").strip()
        
        # Dynamic Title from Episode
        ep_id = "Unknown Episode"
        if episode:
            # Try to get ID from object or dict
            if hasattr(episode, 'episode_id'): ep_id = f"Episode {episode.episode_id}"
            elif isinstance(episode, dict) and 'episode_id' in episode: ep_id = f"Episode {episode['episode_id']}"
            else: ep_id = str(episode)
            
        title_text = f"{ep_id} {clean_target.title()}"
        
        # Legend
        legend = ax.legend(loc='upper right', framealpha=1.0, facecolor='white', edgecolor='black', fontsize=14)
        legend.get_frame().set_linewidth(1.5)
        
        ax.axis('off') 
        plt.title(title_text, fontsize=22, fontweight='bold', pad=20, loc='center')
        plt.tight_layout()
        
        # Save
        filename = os.path.join(output_dir, f"thesis_map_clean_{clean_target.replace(' ', '_')}.png")
        plt.savefig(filename, dpi=600, bbox_inches='tight')
        plt.close(fig)
        print(f"   💾 High-Quality Map saved to: {filename}\n")
        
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

    def get_action(self, rgb_image_path, depth_image_path, goal, current_pose, current_step, sim_instance=None):
        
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
            print(f"🆘 STUCK DETECTED. Switching to Recovery. \n")
            self.stuck_event_counter += 1
            decision_reason = "Stuck detected (Collision/No Move)"
            self.state_mode = "RECOVERY"
            # self.state.trigger_event = "Stuck detected"
            self.state.trigger_event_history.append(self.state.trigger_event)
            self.state.recovery_steps = 0
            
            # Reset triggers immediately so we don't re-enter later
            self.state.zero_movement_counter = 0
            self.state.collision_counter = 0
            self.state.stuck_counter = 0
            
        # --- RECOVERY MODE EXECUTION ---
        if self.state_mode == "RECOVERY":
            print(f"🩹 RECOVERY SEQ: Step {self.state.recovery_steps}")
            self.state_counter_recovery += 1
            self.state.recovery_steps += 1
            
            # --- STEP 1: SENSE SITUATION (With Short Memory) ---
            is_lidar_blocked, obs_info = self.mapHandler.check_pcd_collision(current_pose, os.path.dirname(rgb_image_path))
            
            if isinstance(obs_info, tuple) and obs_info[0] > 0:
                # Obstacle on Right -> Escape Left
                self.state.recovery_escape_direction = "turn_left" 
                print("   -> Strategy: Obstacle on Right. Committing to LEFT escape.\n")
            else:
                # Obstacle on Left (or unknown) -> Escape Right
                self.state.recovery_escape_direction = "turn_right" 
                print("   -> Strategy: Obstacle on Left/Front. Committing to RIGHT escape.\n")
            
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
                        break
            
            if is_lidar_blocked and not front_blocked:
                 # Debug only if we have a current hit that we are ignoring
                 obs_x, obs_z = obs_info if isinstance(obs_info, tuple) else (0,0)
                 print(f"   -> Lidar hit at X={obs_x:.2f}/Z={obs_z:.2f}, but deemed passable.")

            # --- STEP 2: DECIDE IF FREE ---
            if self.state.recovery_steps > 1:
                if moved_dist > 0.15 and not front_blocked and not collision_proxy:
                    print("✅ FREEDOM! Agent is free. Resuming mission.")
                    
                    self.recovery_success_counter += 1
                    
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
                    action = "turn_right"
                    decision_reason = "Recovery Success: Freed"
                    self.last_action = action
                    self.state.trigger_event = "Recovery successful"
                    self.state.trigger_event_history.append(self.state.trigger_event)
                    return action, decision_reason

            # --- STEP 5: HARD LIMIT ---
            if self.state.recovery_steps > 20:
                print("💀 RECOVERY FAILED. Robot is wedged. Ending episode.")
                self.recovery_failure_counter += 1
                decision_reason = "Recovery failed (Timeout)"
                self.state.trigger_event = decision_reason
                self.state.trigger_event_history.append(self.state.trigger_event)
                return "stop", decision_reason

            # --- DETERMINISTIC SEQUENCE ---
            step = self.state.recovery_steps
            escape_turn = self.state.recovery_escape_direction
            
            # Crash Detection: Grinding (no move) OR Hard Bump
            just_crashed = (self.state.last_action == "move_forward") and (collision_proxy or moved_dist < 0.05)

            if just_crashed:
                print("⚠️ Crash/Stall detected during recovery move.")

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
                if step == 10 and is_lidar_blocked and isinstance(obs_info, tuple):
                    obs_x, _ = obs_info
                    # Recalculate best turn: If obs is on right (>0), turn left.
                    new_strategy = "turn_left" if obs_x > 0 else "turn_right"
                    
                    if new_strategy != self.state.recovery_escape_direction:
                        print(f"🔄 [Escalation] Situation changed (X={obs_x:.2f}). Switching strategy to {new_strategy}.")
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
        
        # --- NORMAL OPERATION MODES ---
        map_context = {}
        map_available = False
        
        # --- STEP 1: PERCEPTION PASS ---
        
        # --- Map-Based Perception ---
        if self.cfg.use_semantic_map and self.state_mode != "VISION_CONFIRMATION":
            map_context = self.mapHandler.get_semantic_context(current_pose, goal)
            map_available = map_context.get("status") == "FOUND"
            
            if map_context.get("status") == "GOAL_NOT_IN_MAP" and self.cfg.use_vision == False and self.state_mode != "VISION_CONFIRMATION":
                print("🗺️ Semantic Map Context: NO VALID TARGET FOUND.\n")
                action = "stop"
                decision_reason = "Goal not in semantic map and vision disabled. Terminating instantly."
                return action, decision_reason
        
        general_perception_prompt = ""
        general_perception_raw = ""
        general_perception_json = {}
        found_objects = []
        possible_match = False
        is_goal_visible = False
        
        vision_target = None
        target_perception_prompt = ""
        target_perception_raw = ""
        target_perception_json = {}
            
        # --- Vision-Based Perception ---
        if self.cfg.use_vision and self.state_mode != "VISION_CONFIRMATION":

            # General Perception 
            general_perception_prompt = tools.create_general_perception_prompt()
            general_perception_raw = self._generate(rgb_image_path, general_perception_prompt)
            general_perception_json = tools.parse_json_output(general_perception_raw)
            
            # Extract labels
            found_objects = [obj.get("label", "").lower() for obj in general_perception_json.get("objects", [])]
            print(f"🧪 General Scan Found: {found_objects}")
            
            # --- STEP 2: CONDITIONAL TARGET CHECK ---
            # The Check: Is the target part of the general perception answer?
            goal_key = goal.lower().replace("find the ", "").strip()
            possible_match = any(goal_key in label for label in found_objects)

            if possible_match:
                print(f"🎯 Goal '{goal}' detected in general scan! Verifying details...\n")
                
                # Run the target searching prompt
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

                    if vision_target['status'] == "high" and vision_target['confirmed'] and (self.state_mode == "MAP_TRACKING" or self.state_mode == "VISION_EXPLORATION"):
                        self.state_mode = "INITIALIZATION"
                        self.state.trigger_event = "High confidence target detected"
                        self.state.trigger_event_history.append(self.state.trigger_event)
                        self.objectPerceptionTracker.lock_vision_target(vision_target)

                else:
                    print("👀 PERCEPTION TRACKER: Searching...\n")
            
            else:
                print(f"⏩ Goal '{goal}' NOT seen in general scan. Skipping detailed check.\n")
        
        else:
            vision_target = None

        # 1. Update State
        print(f"🧠 Agent State | Moved: {moved_dist:.3f}m | StuckCount: {self.state.stuck_counter} | OscillationScore: {self.state.oscillation_score} \n")
            
        # Check blockade infront of the robot
        lidar_blocked = self.mapHandler.check_pcd_collision(current_pose, os.path.dirname(rgb_image_path))
        
        # State INTIALIZATION -> Make 360 turn to scan environment
        if self.state_mode == "INITIALIZATION":
            print("🎯 STATE MODE: INITIALIZATION\n")
            self.state_counter_initialization += 1

            # COLLECT & DEDUPLICATE CANDIDATES
            # Only consider "decent" detections to avoid storing garbage
            if vision_target and vision_target.get('score', 0) > 0.6:
                obj_id = vision_target.get('id', 'unknown')
                # Calculate fresh 3D coordinates
                temp_coords = self.objectPerceptionTracker.get_3d_coordinates(
                    vision_target, depth_image_path, current_pose
                )
                
                if temp_coords:
                    dist = math.sqrt((temp_coords[0] - current_pose['x'])**2 + (temp_coords[2] - current_pose['z'])**2)
                    
                    print(f"-> Distance to Candidate: {dist:.2f}m\n")
                    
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
                        print(f"📝 Updated Candidate {obj_id}: Score {vision_target['score']:.2f} at {dist:.2f}m\n")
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
                print(f"👀 Best Visual Option: {best_vis_candidate['dist']:.2f}m (Score {best_vis_candidate['score']:.2f})\n")
            
            # B. Get Map Candidate
            map_candidate_dist = float('inf')
            map_coords = None
            
            if map_available:
                map_coords = map_context.get("target_coords")
                if map_coords:
                    map_candidate_dist = math.sqrt((map_coords[0] - current_pose['x'])**2 + (map_coords[2] - current_pose['z'])**2)
                    print(f"🗺️ Map Option: {map_candidate_dist:.2f}m\n")
                    
            # --- DECISION PHASE ---
            
            # 1. Prepare Context for LLM
            context_data = {
                "goal": goal,
                "last_event": self.state.trigger_event,
                "vision": {
                    "visible_objects": found_objects,
                    "target_found": True if best_vis_candidate else False,
                    "confidence": best_vis_candidate['score'] if best_vis_candidate else 0.0,
                    "distance": best_vis_candidate['dist'] if best_vis_candidate else 99.0
                },
                "map": {
                    "status": map_context.get("status", "UNAVAILABLE"),
                    "target_coords": map_context.get("target_coords", "None"),
                    "distance": map_candidate_dist if map_candidate_dist is not None else 99.0
                }
            }

            # 2. Call the Prompt (Only happens here!)
            decision_prompt = tools.create_high_level_reasoning_prompt(context_data)
            
            # We pass None for the image to save tokens, as we already extracted the text data above
            decision_response_raw = self._generate(rgb_image_path, decision_prompt)
            decision = tools.parse_json_output(decision_response_raw)
            
            next_state = decision.get("next_state", "VISION_EXPLORATION")
            decision_reason = decision.get("reason", "Defaulting to exploration")
            
            print(f"💡 LLM CHOICE: {next_state} | Reason: {decision_reason} \n")
            
            self.logger.log_decision(current_step, decision_prompt, decision_response_raw, context_data, next_state, decision_reason)
            
            if self.state_mode != next_state:
                self.state_switch_counter += 1
            
            # 3. Apply the Decision (Switch State)
            self.state_mode = next_state
            
            print(f"🚦 SWITCHING TO STATE: {self.state_mode}\n")
            
            # 4. Setup the new state (Initialize variables)
            if next_state == "MAP_TRACKING":
                if map_context.get("target_coords"):
                    self.current_target_coords = map_context["target_coords"]
                else:
                    # LLM Hallucinated? Fallback.
                    print("⚠️ LLM chose Map, but no coords found. Falling back to Exploration. \n")
                    self.state_mode = "VISION_EXPLORATION"
                    print(f"🚦 SWITCHING TO STATE: {self.state_mode}\n")
            elif next_state == "VISION_TRACKING":
                self.objectPerceptionTracker.lock_vision_target(vision_target)

        # State MAP_TRACKING -> Follow coordinates retrieved from the semantic map
        if self.state_mode == "MAP_TRACKING":
            print("🎯 STATE MODE: MAP TRACKING \n")
            self.state_counter_map_tracking += 1
            
            decision_reason = "Tracking map"
            
            # Get Semantic Context from Map
            if not map_context and self.cfg.use_semantic_map:
                map_context = self.mapHandler.get_semantic_context(current_pose, goal)
            print(f"🔍 Map Context: {map_context} | Lidar Blocked: {lidar_blocked}\n")
            
            floor_check = None
            
            if map_context.get("status") == "FOUND":
                self.current_target_coords = map_context["target_coords"]
                floor_check = self.mapHandler.floor_check(current_pose, self.current_target_coords)
                print(f"🛗 Floor Check: Goal Reachable = {floor_check}\n")
            else:
                if self.cfg.use_vision:
                    self.state_mode = "INITIALIZATION"
                    self.state.trigger_event = "Map target not found"
                    self.state.trigger_event_history.append(self.state.trigger_event)
                    self.current_target_coords = None
                    decision_reason = "Target unavailable. Switching to exploration"
                    action = "turn_left" if random.random() > 0.5 else "turn_right"
                    print("⚠️ Map target lost. Switching to Exploration.\n")
                else:
                    print("⚠️ Map target lost and no vision available. Stopping.\n")
                    return "stop", "Map target lost. No vision."
                
            if floor_check == False:
                print("⚠️ Goal is not on a reachable floor. Switching targets...\n")
                self.state_mode = "INITIALIZATION"
                self.state.trigger_event = "Goal on unreachable floor"
                self.state.trigger_event_history.append(self.state.trigger_event)
                self.mapHandler.unlock_target()
                self.current_target_coords = None
                action = "turn_left" if random.random() > 0.5 else "turn_right"
                
            if self.current_target_coords:
                # STRATEGY A: INTELLIGENT NAVIGATION
                print(f"🗺️ Map Goal Found at {self.current_target_coords}. Engaging Auto-Pilot.\n")
        
        # State VISION_TRACKING -> Follow visual target if detected and ignore map coordinates
        if self.state_mode == "VISION_TRACKING":
            print("🎯 STATE MODE: VISION TRACKING \n")
            self.state_counter_vision_tracking += 1
            
            vision_coords = None
            new_viewpoint = None 
            
            # 1. Get fresh 3D coordinates from the tracker
            if vision_target is not None:
                vision_coords = self.objectPerceptionTracker.get_3d_coordinates(
                    vision_target, 
                    depth_image_path, 
                    current_pose
                )
                
                # Only generate a viewpoint if we have a valid object position
                if vision_coords:
                    
                    self.current_object_center = vision_coords
                    
                    new_viewpoint = self.planner.generate_grid_viewpoint(
                        vision_coords, 
                        self.mapHandler, 
                        current_pose
                    )
                    
                    if new_viewpoint:
                        print(f"🎯 Grid Viewpoint Generated: {new_viewpoint}\n")
                    else:
                        print("⚠️ Grid Viewpoint Generation Failed. Using Raw Coords.\n")
                        new_viewpoint = vision_coords # Fallback to object center
                
                self.target_lost_counter = 0
            else:
                self.target_lost_counter += 1
            
            # 2. Decide: Do we update our "Active Goal"?
            should_update = False
            
            if new_viewpoint:
                # SANITY CHECK: Don't update if object is at the edge (unreliable depth)
                side = vision_target.get('side', 'center')
                score = vision_target.get('score', 0.0)
                
                # Update if Center & Good Score
                if side == 'center' and score > 0.6:
                    should_update = True
                    print("UPDATING VISUAL TARGET (Good View) \n")
                
                # OR if we have NO previous target yet
                elif getattr(self, "last_vision_coords", None) is None:
                    should_update = True

            # 3. Execute the Update (With Jitter Check)
            if should_update and new_viewpoint:
                dist_change = 0.0
                # Compare NEW VIEWPOINT against OLD TARGET
                if hasattr(self, "last_vision_coords") and self.last_vision_coords:
                    dist_change = math.sqrt(
                        (new_viewpoint[0] - self.last_vision_coords[0])**2 + 
                        (new_viewpoint[2] - self.last_vision_coords[2])**2
                    )
                
                # Prevent jitter: Only update if change is plausible (< 3.0m)
                if dist_change < 3.0: 
                    print(f"📍 Visual Lock! Updating Goal to: {new_viewpoint}\n")
                    
                    # SAVE this as the new history
                    self.last_vision_coords = new_viewpoint
                else:
                    print(f"⚠️ Ignored visual jump of {dist_change:.2f}m (Sensor Noise?)\n")

            # 4. Final Target Selection
            vision_current_target_coords = getattr(self, "last_vision_coords", None)

            # --- SAFETY CHECK ---
            if vision_current_target_coords is None:
                print("⚠️ Vision Tracking Active, but NO coordinates available. slightly rotating.\n")
                self.state_mode = "INITIALIZATION"
                self.state.trigger_event = "Vision target lost"
                self.state.trigger_event_history.append(self.state.trigger_event)
                return "turn_right", "Vision Depth Retry"

            # 5. Distance Check & Re-Init
            rx, rz = current_pose['x'], current_pose['z']
            vx, vz = vision_current_target_coords[0], vision_current_target_coords[2]
            dist_to_vision = math.sqrt((vx - rx)**2 + (vz - rz)**2)
            
            if self.target_lost_counter > 3 and dist_to_vision > 2:
                self.state_mode = "INITIALIZATION"
                self.state.trigger_event = "Target lost & too far away"
                self.state.trigger_event_history.append(self.state.trigger_event)
                return "turn_right", "Target lost & too far -> Re-init"

            # 6. Drive!
            self.current_target_coords = vision_current_target_coords
        
        # State VISION_EXPLORATION -> Explore visually for the target
        if self.state_mode == "VISION_EXPLORATION":
            print("🎯 STATE MODE: VISION EXPLORATION \n")
            self.state_counter_vision_exploration += 1
            
            if self.exploration_coords:
                self.exploration_timer += 1
                
                # Check Timeout
                if self.exploration_timer > 30:
                    print("⌛ Waypoint Timeout (40 steps). Picking new point.\n")
                    self.exploration_coords = None
                    self.exploration_timer = 0
            
            # # --- SAMPLING LOGIC ---
            # if self.exploration_coords is None:
            #     print("🧭 Picking new random exploration waypoint...\n")
                
            #     if self.cfg.use_shortest_path_follower == False:
                
            #         new_point = self.planner.sample_valid_point(
            #             current_pose, 
            #             self.mapHandler, 
            #             exploration_history=self.exploration_history,
            #             min_dist=1.5, 
            #             max_dist=6.0, 
            #             history_avoid_radius=1.5
            #         )
                
            #     else:
            #         new_point = self.planner.sample_navmesh_point(self.sim_instance, current_pose)
                
            #     if new_point:
            #         self.exploration_coords = new_point
            #         self.exploration_timer = 0 # Reset Timer
            #         self.sampling_failure_count = 0
                    
            #         # HISTORY MANAGEMENT (Caller Side)
            #         self.exploration_history.append(tuple(new_point))
                    
            #         # Keep only last 30 points
            #         if len(self.exploration_history) > 30:
            #             self.exploration_history = self.exploration_history[-30:]
                        
            #         print(f"✅ New Waypoint set: {new_point} (History len: {len(self.exploration_history)})\n")
            #     else:
                    
            #         if self.sampling_failure_count > 10:
            #             print("🛑 STUCK: No valid frontiers found. Stopping episode.")
            #             action = "stop"
            #             decision_reason = "Navigation Stagnation"
            #             return "stop", "Navigation Stagnation"
                    
            #         else:
            #             print("❌ Sampling returned None. Forcing random turn.")
            #             self.sampling_failure_count += 1
            #             print(f"Sampling Failures: {self.sampling_failure_count}\n")
            #             self.state_mode = "INITIALIZATION"
            #             self.state.trigger_event = "No waypoint sampled. Random turn"
            #             self.state.trigger_event_history.append(self.state.trigger_event)
            #             decision_reason = "No waypoint sampled. Random turn"
            #             action = "turn_right"
            #             return action, decision_reason 
            
            # 2. SAMPLING LOGIC
            if self.exploration_coords is None:
                # --- TRACK B: HYBRID (Use Room Knowledge) ---
                if self.cfg.use_semantic_map == "True":
                    print("🧭 HYBRID: Using semantic map knowledge to prioritize rooms...\n")
                    room_data = self.mapHandler.get_room_contents()
                    
                    print(f"🧠 Room Data for LLM: {room_data}\n")
                    # Call the LLM to get prioritized rooms
                    exploration_strategy_prompt = tools.create_exploration_strategy_prompt(goal, room_data)
                    exploration_strategy_response_raw = self._generate(rgb_image_path, exploration_strategy_prompt)
                    exploration_strategy_json = tools.parse_json_output(exploration_strategy_response_raw)
                    
                    print(f"🧠 LLM Room Strategy: {exploration_strategy_json}\n")
                    
                    strategy = exploration_strategy_json.get("strategy", {})
                    
                    # Pruning/Termination Check
                    if strategy.get("terminate", False):
                        action = "stop"
                        decision_reason = f"Semantic Pruning: Goal {goal} not plausible in remaining areas."
                        return action, decision_reason

                    # Find the best unvisited room
                    best_room_id = None
                    for rank in strategy.get("rankings", []):
                        r_id = rank["cluster_id"]
                        if not self.mapHandler.cluster_inventory[r_id]["visited"]:
                            best_room_id = r_id
                            break
                    
                    if best_room_id:
                        new_point = self.mapHandler.cluster_inventory[best_room_id]["nav_goal"]
                        self.mapHandler.cluster_inventory[best_room_id]["visited"] = True
                        print(f"🧠 HYBRID: Moving to {best_room_id} based on LLM Priority.")
                    else:
                        # Fallback to random if all clusters are 'visited' but goal not found
                        new_point = self.planner.sample_navmesh_point(self.sim_instance, current_pose)

                # --- TRACK C: VISION ONLY (Your current Random Logic) ---
                else:
                    print("🧭 VISION ONLY: Picking random exploration waypoint...\n")
                    if self.cfg.use_shortest_path_follower == False:
                        new_point = self.planner.sample_valid_point(
                            current_pose, self.mapHandler, 
                            exploration_history=self.exploration_history,
                            min_dist=1.5, max_dist=6.0, history_avoid_radius=1.5
                        )
                    else:
                        new_point = self.planner.sample_navmesh_point(self.sim_instance, current_pose)

                # 3. Apply New Point
                if new_point:
                    self.exploration_coords = new_point
                    self.exploration_timer = 0
                    self.sampling_failure_count = 0
                    self.exploration_history.append(tuple(new_point))
                    if len(self.exploration_history) > 30:
                        self.exploration_history = self.exploration_history[-30:]
                else:
                    # Handle Failure
                    self.sampling_failure_count += 1
                    if self.sampling_failure_count > 10:
                        return "stop", "Navigation Stagnation"
                    self.state_mode = "INITIALIZATION"
                    return "turn_right", "Sampling failed, retrying via re-init"
            
            self.current_target_coords = self.exploration_coords
        
        # Plan the action
        if self.current_target_coords and self.state.goal_reached == False:
            
            if self.cfg.use_shortest_path_follower == False:
            
                action = self.planner.plan_action(
                        current_pose, 
                        self.current_target_coords, 
                        lidar_blocked, 
                        self.mapHandler,
                        current_step
                    )
            
            else:
                try:
                    # Habitat's follower expects the target as a 3D numpy array
                    # Ensure current_target_coords is a numpy array [x, y, z]
                    target_node = np.array(self.current_target_coords, dtype=np.float32)
                    action_idx = self.state.follower.get_next_action(target_node)
                    
                    # Habitat Actions are integers: 0=stop, 1=forward, 2=left, 3=right
                    action_mapping = {0: "Goal reached", 1: "move_forward", 2: "turn_left", 3: "turn_right"}
                    action = action_mapping.get(action_idx, "turn_right")
                        
                except Exception as e:
                    print(f"❌ Oracle Pathing Failed: {e}")
                    action = "turn_right"
            
            if action == "Goal reached":
                # self.state_mode = "INITIALIZATION"
                self.state.trigger_event = "Goal coordinates reached"
                self.state.trigger_event_history.append(self.state.trigger_event)
                self.state_mode = "VISION_CONFIRMATION"
                self.state.goal_reached = True
                action = "turn_right"
                decision_reason = "Goal coordinates reached. Starting confirmation."
                self.state.last_action = action
                return action, decision_reason
            
        # State VISION_CONFIRMATION -> Final "Nod-and-Turn" check at the goal location
        if self.state_mode == "VISION_CONFIRMATION":
            print("🎯 STATE MODE: VISION CONFIRMATION (Goal Reached)\n")
            self.state_counter_vision_confirmation += 1
            
            # --- 0. INITIALIZATION & DATA CAPTURE (Run Once) ---
            if self.state.confirmation_step == 0:
                self.state.confirmation_step = 0
                self.state.confirmation_aligned = False # New flag for alignment phase
                
                # CAPTURE TARGET for alignment before we delete it
                if self.state.align_target is None:
                    if getattr(self, 'current_object_center', None) is not None:
                        self.state.align_target = self.current_object_center
                        print(f"   📐 Locking on VISUAL CENTER: {self.state.align_target}")
                    elif self.current_target_coords is not None:
                        self.state.align_target = self.current_target_coords
                        print(f"   📐 Locking on NAV COORDS: {self.state.align_target}")
                    
                # print(f"Current target coords: {self.current_target_coords}\n")
                # print(f"Alignment target coords: {self.state.align_target}\n")
                
                # NOW clear the variables as requested
                if self.current_target_coords:
                    self.target_history.append(tuple(self.current_target_coords))
                
                self.current_target_coords = None
                self.last_vision_coords = None
                self.exploration_coords = None
                self.map_coords = None
                self.mapHandler.unlock_target()
                self.objectPerceptionTracker.unlock_vision_target()
            
            # --- 1. ALIGNMENT PHASE ---
            # We stay in this block until we are facing the target
            if not self.state.confirmation_aligned:
                if self.state.align_target:
                    # Calculate Angle
                    obj_x, _, obj_z = self.state.align_target
                    rob_x, rob_z = current_pose['x'], current_pose['z']
                    
                    dx = obj_x - rob_x
                    dz = obj_z - rob_z
                    
                    # Habitat Angle Math (-Z Forward, X Right)
                    target_rad = math.atan2(-dx, -dz)
                    target_deg = math.degrees(target_rad) % 360
                    current_heading = current_pose['heading']
                    
                    diff = (target_deg - current_heading + 180) % 360 - 180
                    
                    print(f"📐 Confirmation Alignment: Error {diff:.1f}°\n")
                    
                    if abs(diff) > 15:
                        # Turn towards target
                        action = "turn_left" if diff > 0 else "turn_right"
                        self.state.last_action = action
                        return action, "Confirmation: Aligning to Target"
                    else:
                        print("   ✅ Alignment Good. Starting Sequence.\n")
                        self.state.confirmation_aligned = True
                else:
                    print("   ⚠️ No target to align to. Skipping alignment.\n")
                    self.state.confirmation_aligned = True

            if self.state.confirmation_aligned:
                # print("   ✅ Already Aligned. Continuing Sequence.\n")
                # --- 2. SEQUENCE DEFINITION ---
                sequence = [
                    ("look_down", True),   
                    ("turn_left", True),   
                    ("turn_right", True),  
                    ("turn_right", True),  
                    ("look_up", False),  
                    ("turn_left", False), 
                    ("turn_left", False),      
                    ("look_up", True),  
                    ("turn_right", True),  
                    ("turn_right", True),
                    ("turn_left", True),    
                    ("look_down", False)   
                ]
                
                step_idx = self.state.confirmation_step
                
                last_tilt = ""
                
                target_perception_prompt_confirmation = tools.create_target_perception_prompt(goal)
                target_perception_raw_confirmation = self._generate(rgb_image_path, target_perception_prompt_confirmation)
                target_perception_json_confirmation = tools.parse_json_output(target_perception_raw_confirmation)
                # print(f"👁️ Confirmation Scan Perception Raw: {target_perception_raw_confirmation}\n")
                is_goal_visible = target_perception_json_confirmation.get("goal_visible", False)
                
                # print(f"👁️ Confirmation Scan Perception: Goal Visible = {is_goal_visible}\n")
                
                if is_goal_visible:
                    
                    # Check 3d coordinate distance
                    scaled_detection_confirmation = tools.scale_bounding_box(target_perception_json_confirmation.get("bbox", [0,0,0,0]), img_width=self.IMG_W, img_height=self.IMG_H)       
                    scaled_detection_confirmation = {
                        "bbox": scaled_detection_confirmation,
                        "confidence": target_perception_json_confirmation.get("confidence", "low")
                    }

                    vision_target_confirmation = scaled_detection_confirmation
                    detection_coords = self.objectPerceptionTracker.get_3d_coordinates(
                        vision_target_confirmation, 
                        depth_image_path, 
                        current_pose
                    )
                    
                    ' Log Confirmation Data '
                    self.logger.log_confirmation(current_step, target_perception_prompt_confirmation, target_perception_raw_confirmation, target_perception_json_confirmation, rgb_image_path)
                    
                    print(f"🎯 Confirmation Detection Coordinates: {detection_coords}\n")
                    
                    if detection_coords and self.state.align_target:
                        dist_to_target = math.sqrt(
                            (detection_coords[0] - self.state.align_target[0])**2 + 
                            (detection_coords[2] - self.state.align_target[2])**2
                        )
                        
                        print(f"   🎯 Confirmation Detection Distance: {dist_to_target:.2f}m\n")
                        
                        if dist_to_target < 2.5:  # Threshold for confirming it's the same object
                            print(f"Goal confirmed within distance threshold. Current hits: {self.goal_visible_hits + 1}\n")
                            self.goal_visible_hits += 1
                
                if self.goal_visible_hits > 1:
                    # --- 3. SUCCESS ---
                    print(f"✅ GOAL VERIFIED! Target visible during confirmation scan.\n")
                    print("   🛑 Object Confirmed. Stopping Episode.\n")
                    
                    self.state.goal_reached = False
                    self.goal_visible_hits = 0
                    
                    # Reset State
                    self.state.confirmation_step = 0
                    self.state.confirmation_aligned = False
                    self.state.align_target = None
                    self.state.trigger_event = ""
                    
                    # self.logger.log_internal_metrics(current_step, self.state_counter_initialization, self.state_counter_map_tracking, self.state_counter_vision_tracking, self.state_counter_vision_exploration, self.state_counter_vision_confirmation, self.state_counter_recovery, self.state_switch_counter, self.stuck_event_counter, self.recovery_success_counter, self.recovery_failure_counter, self.planner.astar_failed_counter, self.mapHandler.candidate_switches)
                    
                    # Reset state counters
                    self.state_counter_initialization = 0
                    self.state_counter_map_tracking = 0
                    self.state_counter_vision_tracking = 0
                    self.state_counter_vision_exploration = 0
                    self.state_counter_vision_confirmation = 0
                    self.state_counter_recovery = 0
                    self.state_switch_counter = 0
                    self.stuck_event_counter = 0
                    self.recovery_success_counter = 0
                    self.recovery_failure_counter = 0
                    self.planner.astar_failed_counter = 0
                    self.sampling_failure_count = 0
                    
                    self.mapHandler.candidate_switches = 0
                    
                    action = "stop"
                    decision_reason = "Goal Confirmed"
                    self.state.last_action = action
                    
                    return action, decision_reason

                # --- 4. EXECUTE SEQUENCE ---
                if step_idx < len(sequence):
                    action, _ = sequence[step_idx]
                    
                    if action == "look_up" or action == "look_down":
                        last_tilt = action
                        
                    print(f"👀 Confirmation Scan Step {step_idx+1}/{len(sequence)}: {action}")
                    
                    self.state.last_action = action
                    self.state.confirmation_step += 1
                    return action, "Goal Confirmation Sequence"
                
                else:
                    # --- 5. FAILURE ---
                    print("❌ Confirmation Failed. Target not visible at Goal Coordinates.\n")
                    
                    # Reset State
                    self.state.confirmation_step = 0
                    self.state.confirmation_aligned = False
                    self.state.align_target = None
                    self.state.goal_reached = False
                    
                    self.state_mode = "INITIALIZATION"
                    self.state.trigger_event = "Vision Confirmation Failed"
                    self.state.trigger_event_history.append(self.state.trigger_event)
                    action = "turn_right"
                    decision_reason = "Confirmation Failed (Not Visible)"
                    self.state.last_action = action
                    
                    return action, decision_reason
        
        if self.planner.astar_failed_counter > 5:
            self.mapHandler.unlock_target()
            self.objectPerceptionTracker.unlock_vision_target()
            self.exploration_coords = None
            self.sampling_failure_count = 0
            actual = "turn_right"
            decision_reason = "A* Failed."
            self.state_mode = "INITIALIZATION"
            self.state.trigger_event = "A* Planning to map coordinates failed"
            self.state.trigger_event_history.append(self.state.trigger_event)
            
        if self.logger:            
            self.logger.log_perception(current_step, target_perception_prompt, target_perception_raw, target_perception_json, general_perception_prompt, general_perception_raw, rgb_image_path, self.objectPerceptionTracker.get_tracks())
            save_dir = os.path.join(self.cfg.data_path, self.scene_id, self.episode_number, "debug_view")
            os.makedirs(save_dir, exist_ok=True)
            tools.visualize_alignment(sim_instance, rgb_image_path, self.mapHandler.pcd_points, save_dir)
        
        print(f"➡️ Action Chosen: {action.upper()}\n{'-'*40}\n")
        
        self.state.last_action = action
        
        return action, decision_reason