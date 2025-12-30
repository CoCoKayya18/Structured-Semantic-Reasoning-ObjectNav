import os
import json
import pickle
import numpy as np
import networkx as nx
from scipy.spatial import KDTree
from tqdm import tqdm

# CONFIG
MAPS_ROOT = "data/dualmap/output/maps"
MAX_CONNECTION_DIST = 3.0  # Meters

def save_graph_to_json(G, output_path):
    """Converts NetworkX graph to a JSON-serializable format and saves it."""
    graph_data = {
        "nodes": [],
        "edges": []
    }
    
    # Save Nodes
    for node_id, data in G.nodes(data=True):
        graph_data["nodes"].append({
            "id": node_id,
            "label": data.get("label", "unknown"),
            "position": data.get("pos", [0,0,0])
        })
        
    # Save Edges
    for u, v, data in G.edges(data=True):
        graph_data["edges"].append({
            "source": u,
            "target": v,
            "weight": data.get("weight", 0.0)
        })
        
    with open(output_path, "w") as f:
        json.dump(graph_data, f, indent=2)

def process_scene(scene_id):
    scene_dir = os.path.join(MAPS_ROOT, scene_id)
    
    # --- NEW: Create specific agent_map folder ---
    agent_map_dir = os.path.join(scene_dir, "agent_map")
    os.makedirs(agent_map_dir, exist_ok=True)
    
    output_summary_json = os.path.join(agent_map_dir, "agent_map_summary.json")
    output_graph_pickle = os.path.join(agent_map_dir, "agent_nav_graph.pkl") # Changed extension to .pkl for standard pickle
    output_graph_json = os.path.join(agent_map_dir, "agent_nav_graph.json")
    
    # 1. Load Objects
    pkl_files = [f for f in os.listdir(scene_dir) if f.endswith(".pkl")]
    
    if not pkl_files:
        print(f"⚠️  Skipping {scene_id}: No .pkl objects found.")
        return

    # Helper to load YOLO classes
    try:
        with open("configs/coco_classes.txt", "r") as f:
            classes = [line.strip() for line in f.readlines()]
    except:
        classes = []

    objects = []
    node_data = []
    
    for pkl in pkl_files:
        try:
            with open(os.path.join(scene_dir, pkl), 'rb') as f:
                obj = pickle.load(f)
                
                # Get Center Position
                if hasattr(obj, 'pcd') and hasattr(obj.pcd, 'get_center'):
                    center = obj.pcd.get_center()
                else:
                    continue # Skip invalid objects
                
                # Get Label
                label = "unknown"
                if classes and hasattr(obj, "class_id") and obj.class_id is not None:
                    if 0 <= obj.class_id < len(classes):
                        label = classes[obj.class_id]
                    
                obj_info = {
                    "uid": str(obj.uid),
                    "label": label,
                    "position": center.tolist(), # [x, y, z]
                    "file_path": pkl
                }
                objects.append(obj_info)
                node_data.append(center)
        except Exception as e:
            print(f"   ❌ Error loading {pkl}: {e}")

    # 2. Build Connectivity Graph
    G = nx.Graph()
    
    if len(node_data) > 0:
        positions = np.array(node_data)
        tree = KDTree(positions)
        
        # Add nodes
        for obj in objects:
            G.add_node(obj["uid"], label=obj["label"], pos=obj["position"])
            
        # Add edges
        for i, obj in enumerate(objects):
            # Find neighbors within MAX_CONNECTION_DIST
            indices = tree.query_ball_point(positions[i], r=MAX_CONNECTION_DIST)
            
            for j in indices:
                if i == j: continue 
                
                # Add edge with distance as weight
                dist = np.linalg.norm(positions[i] - positions[j])
                G.add_edge(objects[i]["uid"], objects[j]["uid"], weight=dist)

    # 3. Save "Map Summary"
    summary = {
        "scene_id": scene_id,
        "object_count": len(objects),
        "objects": objects
    }
    
    with open(output_summary_json, "w") as f:
        json.dump(summary, f, indent=2)
        
    # 4. Save Graphs (Both Formats)
    # FIX: Use standard pickle instead of nx.write_gpickle
    with open(output_graph_pickle, 'wb') as f:
        pickle.dump(G, f, pickle.HIGHEST_PROTOCOL)
        
    save_graph_to_json(G, output_graph_json)
    
    print(f"✅ Built Map for {scene_id} ({len(objects)} objects) -> Saved in /agent_map")

def main():
    print("==========================================")
    print("      BUILDING AGENT MAPS (GRAPHS)")
    print("==========================================")
    
    if not os.path.exists(MAPS_ROOT):
        print(f"❌ Map root not found: {MAPS_ROOT}")
        return

    # Find all subdirectories in the maps folder
    scenes = [d for d in os.listdir(MAPS_ROOT) if os.path.isdir(os.path.join(MAPS_ROOT, d))]
    
    if not scenes:
        print("❌ No scenes found.")
        return

    print(f"🌍 Found {len(scenes)} scenes to process.")
    
    for scene_id in tqdm(scenes, desc="Building Graphs"):
        process_scene(scene_id)

    print("\n✨ ALL GRAPHS BUILT (JSON & Pickle) ✨")

if __name__ == "__main__":
    main()