import os
import json
import pickle
import numpy as np
import networkx as nx
from scipy.spatial import KDTree
from tqdm import tqdm

# --- CONFIGURATION ---
MAPS_ROOT = "data/dualmap/output/maps"
MAX_CONNECTION_DIST = 3.0  # Meters

# VLN OPTIMIZATION: Only keep objects that are useful for navigation
# If an object is not in this list, we might skip it (or at least check if it's clutter)
LANDMARK_CLASSES = {
    "chair", "sofa", "bed", "table", "desk", "door", "cabinet", 
    "refrigerator", "counter", "shelf", "sink", "bathtub", "toilet", 
    "tv", "fireplace", "window", "stairs", "couch", "wardrobe"
}

# EXPLICIT BAN LIST (Based on your logs)
CLUTTER_CLASSES = {
    "poster", "picture", "box", "trash can", "towel", "blinds", 
    "curtain", "bag", "clothes", "book", "bottle", "cup", "lamp",
    "stool (distinct from chair)", "cushion", "plant", "fire extinguisher"
}
# ---------------------

def save_graph_to_json(G, output_path):
    """Converts NetworkX graph to a JSON-serializable format."""
    graph_data = {"nodes": [], "edges": []}
    for node_id, data in G.nodes(data=True):
        graph_data["nodes"].append({
            "id": node_id,
            "label": data.get("label", "unknown"),
            "position": data.get("pos", [0,0,0])
        })
    for u, v, data in G.edges(data=True):
        graph_data["edges"].append({
            "source": u, "target": v, "weight": data.get("weight", 0.0)
        })
    with open(output_path, "w") as f:
        json.dump(graph_data, f, indent=2)

def process_scene(scene_id):
    scene_dir = os.path.join(MAPS_ROOT, scene_id)
    agent_map_dir = os.path.join(scene_dir, "agent_map")
    os.makedirs(agent_map_dir, exist_ok=True)
    
    output_summary_json = os.path.join(agent_map_dir, "agent_map_summary.json")
    output_graph_pickle = os.path.join(agent_map_dir, "agent_nav_graph.pkl")
    output_graph_json = os.path.join(agent_map_dir, "agent_nav_graph.json")
    
    # Load Classes
    try:
        with open("configs/coco_classes.txt", "r") as f:
            classes = [line.strip().lower() for line in f.readlines()]
    except:
        print("⚠️ Could not load class list. Filtering might be limited.")
        classes = []

    pkl_files = [f for f in os.listdir(scene_dir) if f.endswith(".pkl")]
    
    objects = []
    node_data = []
    skipped_count = 0
    
    for pkl in pkl_files:
        try:
            with open(os.path.join(scene_dir, pkl), 'rb') as f:
                obj = pickle.load(f)
                
                # 1. Geometry Check
                if not hasattr(obj, 'pcd') or not hasattr(obj.pcd, 'get_center'):
                    skipped_count += 1
                    continue
                
                # --- GHOST FILTER (Result of our previous patch) ---
                # Remove objects that have 0 points so they don't break the graph
                if hasattr(obj.pcd, "points") and len(obj.pcd.points) == 0:
                    skipped_count += 1
                    continue
                
                # 2. Label Resolution
                label = "unknown"
                if classes and hasattr(obj, "class_id") and obj.class_id is not None:
                    if 0 <= obj.class_id < len(classes):
                        label = classes[obj.class_id]

                # 3. INTELLIGENT FILTERING
                # If it is explicitly clutter, skip it.
                if label in CLUTTER_CLASSES:
                    skipped_count += 1
                    continue
                
                # OPTIONAL: Strict Landmark Mode
                # Uncomment the next 3 lines if you ONLY want major furniture
                # if label not in LANDMARK_CLASSES:
                #     skipped_count += 1
                #     continue

                center = obj.pcd.get_center()
                
                obj_info = {
                    "uid": str(obj.uid),
                    "label": label,
                    "position": center.tolist(),
                    "file_path": pkl
                }
                objects.append(obj_info)
                node_data.append(center)
                
        except Exception as e:
            print(f"   ❌ Corrupted PKL: {pkl}")

    # Build Graph
    G = nx.Graph()
    if len(node_data) > 0:
        positions = np.array(node_data)
        tree = KDTree(positions)
        
        for obj in objects:
            G.add_node(obj["uid"], label=obj["label"], pos=obj["position"])
            
        for i, obj in enumerate(objects):
            indices = tree.query_ball_point(positions[i], r=MAX_CONNECTION_DIST)
            for j in indices:
                if i == j: continue 
                dist = np.linalg.norm(positions[i] - positions[j])
                G.add_edge(objects[i]["uid"], objects[j]["uid"], weight=dist)

    # Save
    summary = {
        "scene_id": scene_id,
        "object_count": len(objects),
        "total_raw_objects": len(pkl_files),
        "objects": objects
    }
    
    with open(output_summary_json, "w") as f:
        json.dump(summary, f, indent=2)
        
    with open(output_graph_pickle, 'wb') as f:
        pickle.dump(G, f, pickle.HIGHEST_PROTOCOL)
        
    save_graph_to_json(G, output_graph_json)
    
    print(f"✅ Map Built for {scene_id}")
    print(f"   📉 Condensed: {len(pkl_files)} raw -> {len(objects)} graph nodes")
    print(f"   🗑️  Removed {skipped_count} clutter items")

def main():
    print("==========================================")
    print("      BUILDING AGENT MAPS (FILTERED)")
    print("==========================================")
    
    scenes = [d for d in os.listdir(MAPS_ROOT) if os.path.isdir(os.path.join(MAPS_ROOT, d))]
    for scene_id in tqdm(scenes, desc="Building Graphs"):
        process_scene(scene_id)

if __name__ == "__main__":
    main()

