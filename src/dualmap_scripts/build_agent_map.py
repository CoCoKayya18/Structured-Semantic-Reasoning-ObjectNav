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

def save_graph_to_json(G, output_path):
    """Converts NetworkX graph to a JSON-serializable format for agent reading."""
    graph_data = {"nodes": [], "edges": []}
    for node_id, data in G.nodes(data=True):
        graph_data["nodes"].append({
            "id": node_id,
            "label": data.get("label", "unknown"),
            "category": data.get("label", "unknown"), # Duplicated for tools.py compatibility
            "position": data.get("pos", [0,0,0])
        })
    for u, v, data in G.edges(data=True):
        graph_data["edges"].append({
            "source": u, 
            "target": v, 
            "weight": float(data.get("weight", 0.0))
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
    
    # Load Classes for label resolution
    try:
        with open("configs/coco_classes.txt", "r") as f:
            classes = [line.strip().lower() for line in f.readlines()]
    except:
        classes = []

    pkl_files = [f for f in os.listdir(scene_dir) if f.endswith(".pkl")]
    
    objects = []
    node_data = []
    skipped_count = 0
    
    for pkl in pkl_files:
        try:
            with open(os.path.join(scene_dir, pkl), 'rb') as f:
                obj = pickle.load(f)
                
                # 1. Essential Geometry Check
                if not hasattr(obj, 'pcd'):
                    skipped_count += 1
                    continue
                
                # 2. Ghost Filter: Ensure the object actually has points
                # Use np.asarray to handle open3d point cloud objects correctly
                pts = np.asarray(obj.pcd.points)
                if len(pts) == 0:
                    skipped_count += 1
                    continue
                
                # 3. Label Resolution
                label = "unknown"
                if classes and hasattr(obj, "class_id") and obj.class_id is not None:
                    if 0 <= obj.class_id < len(classes):
                        label = classes[obj.class_id]

                # 4. Inclusion: We keep EVERYTHING now. 
                # This ensures small targets (vases, pictures) remain in the map.
                center = obj.pcd.get_center()
                
                obj_info = {
                    "id": str(obj.uid),
                    "label": label,
                    "category": label, # Added for tools.py DualMapHandler
                    "position": center.tolist(),
                    "file_path": pkl
                }
                objects.append(obj_info)
                node_data.append(center)
                
        except Exception as e:
            print(f"   ❌ Error processing {pkl}: {e}")

    # Build Spatial Graph
    G = nx.Graph()
    if len(node_data) > 0:
        positions = np.array(node_data)
        tree = KDTree(positions)
        
        for obj in objects:
            G.add_node(obj["id"], label=obj["label"], pos=obj["position"])
            
        for i, obj in enumerate(objects):
            # Connect objects that are within walking distance to form a topological map
            indices = tree.query_ball_point(positions[i], r=MAX_CONNECTION_DIST)
            for j in indices:
                if i == j: continue 
                dist = float(np.linalg.norm(positions[i] - positions[j]))
                G.add_edge(objects[i]["id"], objects[j]["id"], weight=dist)

    # Save outputs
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
    print(f"   📊 Kept {len(objects)} / {len(pkl_files)} objects (Skipped {skipped_count} empty/invalid)")

def main():
    print("==========================================")
    print("      BUILDING AGENT MAPS (INCLUSIVE)")
    print("==========================================")
    
    if not os.path.exists(MAPS_ROOT):
        print(f"❌ Error: MAPS_ROOT not found at {MAPS_ROOT}")
        return

    scenes = [d for d in os.listdir(MAPS_ROOT) if os.path.isdir(os.path.join(MAPS_ROOT, d))]
    
    if not scenes:
        print("❓ No scenes found to process.")
        return

    for scene_id in tqdm(scenes, desc="Building Graphs"):
        process_scene(scene_id)

    print("\n✨ All maps generated. Ready for experiment run.")

if __name__ == "__main__":
    main()