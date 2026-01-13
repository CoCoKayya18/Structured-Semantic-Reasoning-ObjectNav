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

class AgentState:
    """Tracks physical state and behavioral patterns."""
    def __init__(self):
        self.prev_pose = None
        self.last_action = None
        self.history = [] 
        
        # Physical Collision Tracking
        self.blocked_forward_cooldown = 0
        self.stuck_counter = 0 # Consecutive physical blocks
        self.blocked_steps_consecutive = 0
        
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
            # self.stuck_counter += 1
            print(f"⚠️ STUCK: Moved {moved_dist:.3f}m")
        else:
            self.blocked_forward_cooldown = max(0, self.blocked_forward_cooldown - 1)
            if self.last_action == "move_forward":
                self.stuck_counter = 0

        # # 2. History & Oscillation Check
        # self.history.append(action_taken)
        # if len(self.history) > 10: self.history.pop(0)

        # Detect [Left, Right, Left, Right] patterns
        # self.oscillation_score = 0
        # if len(self.history) >= 4:
        #     tail = self.history[-4:]
        #     # Check for alternating turns
        #     if (tail == ['turn_left', 'turn_right', 'turn_left', 'turn_right'] or 
        #         tail == ['turn_right', 'turn_left', 'turn_right', 'turn_left']):
        #         self.oscillation_score = 10
        #         print("⚠️ OSCILLATION DETECTED: Dance pattern found.\n")

        self.prev_pose = current_pose
        self.last_action = action_taken
        
        return collision_proxy, moved_dist

class VLNAgent:
    def __init__(self, agent_config, scene_id):
        self.cfg = agent_config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.state = AgentState()
        self.state_mode = "MAP_TRACKING"  # Options: MAP_TRACKING, VISION_TRACKING, VISION_CONFIRMATION
        
        self.scene_id = scene_id
        
        self.objectPerceptionTracker = tracker.PerceptionTracker()
        self.IMG_W = self.cfg.habitatImage.imageWidth
        self.IMG_H = self.cfg.habitatImage.imageHeight
        
        self.mapHandler = tools.DualMapHandler(dualmap_root=self.cfg.dualmap_dir)
        self.logger = tools.DebugLogger(os.path.join(self.cfg.data_path, self.scene_id))
        self.planner = tools.GridPlanner()
        
        self._load_model()
        
        # Goal coordinates
        self.map_target_coords = None
        self.last_vision_coords = None
        self.current_target_coords = None

    def _load_model(self):
        print(f"🤖 Loading Model: {self.cfg.model_path}\n")
        try:
            self.processor = AutoProcessor.from_pretrained(self.cfg.model_path, trust_remote_code=True)
            q_config = {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": torch.bfloat16}
            self.model = AutoModelForVision2Seq.from_pretrained(self.cfg.model_path, device_map="auto", trust_remote_code=True, quantization_config=q_config).eval()
        except Exception as e: print(f"❌ Model Load Failed: {e}\n"); raise e

    def _load_map(self):
        if self.cfg.use_semantic_map and not self.mapHandler.is_map_loaded:
            self.mapHandler.load_map(self.scene_id)
            self.mapHandler.is_map_loaded = True
        else:
            if not self.cfg.use_semantic_map:
                print("⚠️ Semantic Map Loading Skipped (Disabled in Config) \n")
            # else:
            #     print("ℹ️ Semantic Map Already Loaded \n")
            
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

    def get_action(self, rgb_image_path, depth_image_path, goal, current_pose, sim_instance=None):
        
        # Update current robot state and check for collisions
        collision_proxy, moved_dist = self.state.update(current_pose, self.state.last_action)
        
        # 1. Update State
        print(f"🧠 Agent State | Moved: {moved_dist:.3f}m | StuckCount: {self.state.stuck_counter} | OscillationScore: {self.state.oscillation_score} \n")
        
        # Load the map
        if self.cfg.use_semantic_map:
            self._load_map()
        
            # # Get Semantic Context from Map
            # map_context = self.mapHandler.get_semantic_context(current_pose, goal)
            # lidar_blocked = self.mapHandler.check_pcd_collision(current_pose)
            # allowed_actions = self._get_allowed_actions(lidar_blocked, map_context)
            # print(f"🔍 Map Context: {map_context} | Lidar Blocked: {lidar_blocked} | Allowed Actions: {allowed_actions}\n")
        
        else:
            self.state_mode = "VISION_EXPLROATION"
            map_context = NO_MAP_DATA
            
        # Check blockade infront of the robot
        lidar_blocked = self.mapHandler.check_pcd_collision(current_pose)
        
        # General Perception 
        general_perception_prompt = tools.create_general_perception_prompt()
        general_perception_raw = self._generate(rgb_image_path, general_perception_prompt)
        general_perception_json = tools.parse_json_output(general_perception_raw)
        # print(f"🧪 GENERAL PERCEPTION OUTPUT: {general_perception_json}\n")
        
        # Extract labels: e.g., ["office chair", "wooden desk", "white cabinet"]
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

        # State MAP_TRACKING -> Follow coordinates retrieved from the semantic map
        if self.state_mode == "MAP_TRACKING":
            print("🎯 STATE MODE: MAP TRACKING")
            
            # Get Semantic Context from Map
            map_context = self.mapHandler.get_semantic_context(current_pose, goal)
            # allowed_actions = self._get_allowed_actions(lidar_blocked, map_context)
            # print(f"🔍 Map Context: {map_context} | Lidar Blocked: {lidar_blocked} | Allowed Actions: {allowed_actions}\n")
            print(f"🔍 Map Context: {map_context} | Lidar Blocked: {lidar_blocked}\n")
            
            if map_context.get("status") == "FOUND":
                self.current_target_coords = map_context["target_coords"]
                floor_check = self.mapHandler.floor_check(current_pose, self.current_target_coords)
                print(f"🛗 Floor Check: Goal Reachable = {floor_check}\n")
            else:
                self.state_mode = "VISION_EXPLORATION"
                
            if not floor_check:
                print("⚠️ Goal is not on a reachable floor. Exploring randomly...\n")
                action = "turn_left" if random.random() > 0.5 else "turn_right"
                return action
            
            if self.current_target_coords:
                # STRATEGY A: INTELLIGENT NAVIGATION
                print(f"🗺️ Map Goal Found at {self.current_target_coords}. Engaging Auto-Pilot.\n")
                
                # The planner calculates the exact move to reach current_target_coords
                action = self.planner.plan_action(current_pose, self.current_target_coords, lidar_blocked, self.mapHandler)
                
                if action == "stop":
                    print("❌ Goal NOT visually confirmed. Resuming exploration.\n")
                    self.mapHandler.unlock_target()
                    action = "turn_right"
                
                # if action == "stop":
                #     self.state_mode = "VISION_CONFIRMATION"
                #     print("🔄 Switching to VISION CONFIRMATION mode for final verification.\n")
        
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
                # SANITY CHECK: Don't update if object is at the edge (unreliable)
                side = vision_target.get('side', 'center')
                score = vision_target.get('score', 0.0)
                
                # Update if Center & Good Score
                if side == 'center' and score > 0.6:
                    should_update = True
                
                # OR if we have NO previous visual target yet
                elif getattr(self, "last_vision_coords", None) is None:
                    should_update = True

            if should_update:
                dist_change = 0
                # Compare NEW vision coords against OLD vision coords (History)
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
                action = self.planner.plan_action(
                    current_pose, 
                    vision_current_target_coords, 
                    lidar_blocked, 
                    self.mapHandler
                )
            else:
                print("⚠️ No valid target coordinates available. Scanning...")
                action = "turn_right"
            
            # if action == "stop":
            #         self.state_mode = "VISION_CONFIRMATION"
            #         print("🔄 Switching to VISION CONFIRMATION mode for final verification.\n")
        
        # State VISION_EXPLORATION -> Explore visually for the target
        if self.state_mode == "VISION_EXPLORATION":
            print("🎯 STATE MODE: VISION EXPLORATION")

        # State VISION_CONFIRMATION -> Confirm visual target when near map goal
        # if self.state_mode == "VISION_CONFIRMATION":
        #     print("🎯 STATE MODE: VISION CONFIRMATION")
            
        #     # Check with LLM if the goal is visible
        #     visual_confirmation_prompt = tools.create_visual_confirmation_prompt(goal_key)
        #     visual_confirmation_response = self._generate(rgb_image_path, visual_confirmation_prompt)
        #     visual_confirmation_json = json.loads(visual_confirmation_response)
        #     is_goal_visible = visual_confirmation_json.get("goal_visible", False)

        #     if is_goal_visible:
        #         print("✅ Goal visually confirmed! Stopping.\n")
        #         action = "stop"
        #         self.state.goal_reached = True
        #     else:
        #         print("❌ Goal NOT visually confirmed. Resuming exploration.\n")
        #         self.mapHandler.unlock_target()
        #         self.state_mode = "MAP_TRACKING"
        #         action = "turn_right"
        
        # if action == "stop" and self.state == "MAP_TRACKING":
        #     print("❌ Goal NOT visually confirmed. Resuming exploration.\n")
        #     self.mapHandler.unlock_target()
        #     self.state_mode = "MAP_TRACKING"
        #     action = "turn_right"
        
        if not self.current_target_coords:
            # STRATEGY B: RANDOM EXPLORATION (Fallback)
            print("🔍 No Map Goal. Exploring randomly...\n")
            action = "move_forward" if random.random() > 0.2 else "turn_right"
            
            # Safety Override for Exploration
            if action == "move_forward" and lidar_blocked[0]:
                action = "turn_right" if random.random() > 0.5 else "turn_left"
        
        # logger = tools.get_logger()
        if self.logger:
            self.logger.log_perception(target_perception_prompt, target_perception_raw, target_perception_json, general_perception_prompt, general_perception_raw, rgb_image_path, self.objectPerceptionTracker.get_tracks())
            save_dir = os.path.join(self.cfg.data_path, self.scene_id, "current_views")
            os.makedirs(save_dir, exist_ok=True)
            tools.visualize_alignment(sim_instance, rgb_image_path, self.mapHandler.pcd_points, save_dir)
            # logger.log_step(rgb_image_path, nav_prompt, f"DIST:{dist_to_goal:.2f}\n{decision_json}", action)
        
        if action is not None:
            print(f"➡️ Action Chosen: {action.upper()}\n{'-'*40}\n")
        
        self.state.last_action = action
        
        return action