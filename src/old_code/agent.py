import torch
import math
import random
import json
import re
import numpy as np
from transformers import AutoModelForVision2Seq, AutoProcessor
from PIL import Image
import tools 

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
        # 1. Update State
        collision_proxy, moved_dist = self.state.update(current_pose, self.state.last_action)
        
        # 2. Perception & Instance Alignment
        perception_prompt = tools.create_perception_prompt(goal)
        perception_raw = self._generate(rgb_image_path, perception_prompt)
        perception_json = tools.parse_json_output(perception_raw)
        is_goal_visible = perception_json.get("goal_visible", False)

        # 3. Map & Association
        # map_context, dist_to_goal, goal_in_map = "Map Disabled", 99.9, False
        # lock_age = 0
        
        if self.cfg.use_semantic_map:
             tools.map_handler.load_map(scene_id)
             
             # INSTANCE ASSOCIATION
            #  if is_goal_visible and sim_instance:
            #      print("👁️ Goal Visible! Checking Instance Alignment...")
            #      goal_clean = goal.lower().replace("find the ", "").strip()
            #      detect_prompt = f"Detect the {goal_clean}. Output bbox [ymin, xmin, ymax, xmax] (0-1000)."
            #      box_raw = self._generate(rgb_image_path, detect_prompt)
            #      bbox_center = tools.draw_detection(rgb_image_path, box_raw, goal)
                 
            #      if bbox_center:
            #          cands = tools.map_handler.get_candidates(current_pose, goal)
            #          best_cand, score, stats = tools.match_candidate_to_view(sim_instance, cands, bbox_center, (480, 640, 3))
                     
            #          if best_cand is not None:
            #              # Attempt to lock (updates confirmed count)
            #              is_new_lock = tools.map_handler.update_lock(best_cand)
            #              if is_new_lock:
            #                  print(f"🔒 LOCKING onto Visually Confirmed Candidate (Score {score:.1f})")

             # Context & Lock Age
            #  map_context, dist_to_goal, goal_in_map = tools.map_handler.get_semantic_context(current_pose, goal)
            #  lock_age = tools.map_handler.lock_age
        # else:
        #      map_context, dist_to_goal, goal_in_map = "Map Disabled", 99.9, False

        # 4. Progress Gating
        # if goal_in_map:
        #      if dist_to_goal > self.state.last_dist_to_goal + 0.1:
        #          self.state.bad_progress_counter += 1
        #          print(f"⚠️ BAD PROGRESS ({self.state.bad_progress_counter}/2): Dist {dist_to_goal:.2f} > {self.state.last_dist_to_goal:.2f}")
        #      else:
        #          self.state.bad_progress_counter = 0
        #      self.state.last_dist_to_goal = dist_to_goal

        # 5. Stop Logic
        if is_goal_visible and collision_proxy: 
             return "stop"
        if goal_in_map and dist_to_goal < 1.2:
             print(f"🛑 MAP STOP: Distance {dist_to_goal:.2f}m < 1.2m")
             return "stop"

        # 6. LiDAR & Escape (Physical Stuck)
        lidar_blocked, lidar_msg = tools.map_handler.check_pcd_collision(current_pose)
        if lidar_blocked:
            self.state.blocked_steps_consecutive += 1
            self.state.blocked_forward_cooldown = max(self.state.blocked_forward_cooldown, 1)
        else:
            self.state.blocked_steps_consecutive = 0
            
        # 7. Safety Override (Oscillation OR Physical Stuck)
        if self.state.blocked_steps_consecutive >= 3 or self.state.oscillation_score > 5:
            print("🔄 ESCAPE MANEUVER: Blocked or Oscillating. Forcing TURN.")
            return "turn_right"

        # 8. Decision
        allowed_actions = self._get_allowed_actions(lidar_blocked, map_context)
        nav_prompt = tools.create_decision_prompt(
            goal=goal,
            pose=current_pose,
            map_hint=map_context,
            perception_json=perception_json,
            allowed_actions=allowed_actions,
            history_summary=self.state.history[-3:],
            stuck_count=self.state.stuck_counter,
            oscillation_score=self.state.oscillation_score,
            lock_age=lock_age,
            mode="SEARCH" if not goal_in_map else "MAP_GUIDED"
        )
        
        print(f"🧠 Thinking... ({'MAP' if goal_in_map else 'SEARCH'})")
        decision_raw = self._generate(rgb_image_path, nav_prompt)
        decision_json = tools.parse_json_output(decision_raw)

        action = "turn_right"
        if decision_json and "action" in decision_json:
            proposed = decision_json["action"]
            if proposed in allowed_actions: action = proposed
            else: 
                safe = [a for a in allowed_actions if "turn" in a]
                if safe: action = random.choice(safe)
        
        logger = tools.get_logger()
        if logger:
            logger.log_perception(perception_prompt, perception_raw)
            logger.log_step(rgb_image_path, nav_prompt, f"DIST:{dist_to_goal:.2f}\n{decision_json}", action)

        return action