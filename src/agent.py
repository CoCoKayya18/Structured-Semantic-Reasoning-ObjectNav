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

        # 2. History & Oscillation Check
        self.history.append(action_taken)
        if len(self.history) > 10: self.history.pop(0)

        # Detect [Left, Right, Left, Right] patterns
        self.oscillation_score = 0
        if len(self.history) >= 4:
            tail = self.history[-4:]
            # Check for alternating turns
            if (tail == ['turn_left', 'turn_right', 'turn_left', 'turn_right'] or 
                tail == ['turn_right', 'turn_left', 'turn_right', 'turn_left']):
                self.oscillation_score = 10
                print("⚠️ OSCILLATION DETECTED: Dance pattern found.")

        self.prev_pose = current_pose
        self.last_action = action_taken
        
        return collision_proxy, moved_dist

class VLNAgent:
    def __init__(self, agent_config):
        self.cfg = agent_config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.state = AgentState()
        
        self.objectPerceptionTracker = tracker.PerceptionTracker()
        self.IMG_W = self.cfg.habitatImage.imageWidth
        self.IMG_H = self.cfg.habitatImage.imageHeight
        
        tools.map_handler.init_config(self.cfg.dualmap_dir, getattr(self.cfg, "layout_path", None))
        tools.init_debugger(self.cfg.debug_path)
        self._load_model()

    def _load_model(self):
        print(f"🤖 Loading Model: {self.cfg.model_path}")
        try:
            self.processor = AutoProcessor.from_pretrained(self.cfg.model_path, trust_remote_code=True)
            q_config = {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": torch.bfloat16}
            self.model = AutoModelForVision2Seq.from_pretrained(self.cfg.model_path, device_map="auto", trust_remote_code=True, quantization_config=q_config).eval()
        except Exception as e: print(f"❌ Model Load Failed: {e}"); raise e

    def _load_map(self, scene_id):
        if self.cfg.use_semantic_map:
            tools.map_handler.load_map(scene_id)
            tools.map_handler.is_map_loaded = True
        else:
            print("⚠️ Semantic Map Loading Skipped (Disabled in Config)")

    def _generate(self, image_path, prompt):
        messages = [{"role": "user", "content": [{"type": "image", "image": image_path}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[Image.open(image_path)], padding=True, return_tensors="pt").to(self.device)
        with torch.no_grad(): generated_ids = self.model.generate(**inputs, max_new_tokens=300)
        return self.processor.batch_decode(generated_ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]

    def _get_allowed_actions(self, lidar_blocked, map_context):
        allowed = ["turn_left", "turn_right", "move_forward", "stop"]
        if "GOAL_ZONE" in map_context: return ["stop"] 
        if self.state.blocked_forward_cooldown > 0 or lidar_blocked:
            if "move_forward" in allowed: allowed.remove("move_forward")
        return allowed

    def get_action(self, rgb_image_path, goal, current_pose, scene_id, sim_instance=None):
        
        # Load the map
        self._load_map(scene_id)
        
        # 1. Update State
        collision_proxy, moved_dist = self.state.update(current_pose, self.state.last_action)
        print(f"🧠 Agent State | Moved: {moved_dist:.3f}m | StuckCount: {self.state.stuck_counter} | OscillationScore: {self.state.oscillation_score}")
        
        # Get Semantic Context from Map
        map_context = tools.map_handler.get_semantic_context(current_pose, goal)
        lidar_blocked = tools.check_lidar_blockage(sim_instance) if sim_instance else False
        allowed_actions = self._get_allowed_actions(lidar_blocked, map_context)
        print(f"🔍 Map Context: {map_context} | Lidar Blocked: {lidar_blocked} | Allowed Actions: {allowed_actions}")
        
        # 2. Perception & Instance Alignment
        perception_prompt = tools.create_perception_prompt(goal)
        perception_raw = self._generate(rgb_image_path, perception_prompt)
        perception_json = tools.parse_json_output(perception_raw)
        is_goal_visible = perception_json.get("goal_visible", False)

        # Track detections
        scaled_detection = tools.scale_bounding_box(perception_json.get("bbox", [0,0,0,0]), img_width=self.IMG_W, img_height=self.IMG_H)       
        scaled_detection = {
            "bbox": scaled_detection,
            "confidence": perception_json.get("confidence", "low")
        }
        
        self.objectPerceptionTracker.update(scaled_detection, img_size=(self.IMG_H, self.IMG_W))
        target = self.objectPerceptionTracker.get_best_target()
        
        if target:
            print(f"🎯 PERCEPTION TRACKER: {target['status'].upper()} (Score: {target['score']}) | Side: {target['side']} | ID: {target['id']}")
            # tools.draw_boundingbox(rgb_image_path, target['bbox'], save_path="debug_tracker_lock.png")
        else:
            print("👀 PERCEPTION TRACKER: Searching...")
        
        # Local Planning
        target_coords = None
        if map_context.get("status") == "FOUND":
             target_coords = map_context["target_coords"]
        
        # 2. Decide Strategy
        if target_coords:
             # STRATEGY A: INTELLIGENT NAVIGATION
             print(f"🗺️ Map Goal Found at {target_coords}. Engaging Auto-Pilot.")
             
             # The planner calculates the exact move to reach target_coords
             action = self.local_planner.get_action(current_pose, target_coords, lidar_blocked)
             
        else:
             # STRATEGY B: RANDOM EXPLORATION (Fallback)
             # If map doesn't know where the goal is, explore randomly
             print("🔍 No Map Goal. Exploring randomly...")
             action = "move_forward" if random.random() > 0.2 else "turn_right"
             
             # Safety Override for Exploration
             if action == "move_forward" and lidar_blocked:
                 action = "turn_right" if random.random() > 0.5 else "turn_left"

        # --- LOGIC D: STUCK RECOVERY (Keep this!) ---
        if self.state.stuck_counter > 2:
            print("⚠️ STUCK RECOVERY INITIATED")
            action = "turn_left"
        # Local planning end
        
        
        if map_context.get("status") == "FOUND":
            bearing = map_context["bearing_diff"]
            dist = map_context["distance"]

            if map_context.get("status") == "FOUND":
                print(f"🗺️ [DEBUG] Map Target: {map_context['distance']}m away | Bearing Diff: {map_context['bearing_diff']}°")
            else:
                print(f"🗺️ [DEBUG] Map Target: NOT FOUND")
            
            # Default Exploration Strategy (Random Walk)
            # 80% Move Forward, 20% Turn Right
            action = "move_forward" if random.random() > 0.2 else "turn_right"

            # --- LOGIC C: SAFETY OVERRIDE (PCD COLLIDER) ---
            # This is critical so exploration doesn't crash
            if action == "move_forward" and lidar_blocked:
                print("🛡️ BLOCKED! Taking Evasive Action.")
                # If blocked, turn. Randomize direction to avoid getting stuck in corners.
                action = "turn_right" if random.random() > 0.5 else "turn_left"

            # --- LOGIC D: STUCK RECOVERY ---
            if self.state.stuck_counter > 2:
                print("⚠️ STUCK RECOVERY INITIATED")
                action = "turn_left"
            
            logger = tools.get_logger()
            if logger:
                logger.log_perception(perception_prompt, perception_raw, perception_json, rgb_image_path, self.objectPerceptionTracker.get_tracks())
                # logger.log_step(rgb_image_path, nav_prompt, f"DIST:{dist_to_goal:.2f}\n{decision_json}", action)
            
        return action