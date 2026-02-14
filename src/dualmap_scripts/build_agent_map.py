import os
import json
import pickle
import shutil
import numpy as np
import networkx as nx
import pandas as pd
from scipy.spatial import KDTree
from sklearn.cluster import HDBSCAN
from tqdm import tqdm
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from scipy.spatial import ConvexHull

# --- CONFIGURATION ---
MAPS_ROOT = "data/dualmap/output/maps"
MAX_CONNECTION_DIST = 3.0  
ROOM_CLUSTER_RADIUS = 1.2  
MIN_ROOM_OBJECTS = 3
COCO_CLASSES_PATH = "configs/coco_classes.txt"

def save_graph_to_json(G, output_path):
    """Restored: Converts NetworkX graph to JSON for agent/tool compatibility."""
    graph_data = {"nodes": [], "edges": []}
    for node_id, data in G.nodes(data=True):
        graph_data["nodes"].append({
            "id": node_id,
            "label": data.get("label", "unknown"),
            "category": data.get("label", "unknown"),
            "room_id": data.get("room_id", "unclustered"),
            "position": data.get("position", [0,0,0])
        })
    for u, v, data in G.edges(data=True):
        graph_data["edges"].append({
            "source": u, 
            "target": v, 
            "weight": float(data.get("weight", 0.0))
        })
    with open(output_path, "w") as f:
        json.dump(graph_data, f, indent=2)

def visualize_all(G, output_dir):
    """Generates Global Map and Room-Level Crops based on Cluster IDs."""
    room_detail_dir = os.path.join(output_dir, "room_details")
    os.makedirs(room_detail_dir, exist_ok=True)
    
    rooms = {}
    for node, data in G.nodes(data=True):
        rid = data['room_id']
        if rid not in rooms: rooms[rid] = {'position': [], 'nodes': []}
        rooms[rid]['position'].append(data['position'])
        rooms[rid]['nodes'].append(data)

    cmap = plt.get_cmap('Set3')
    
    # 1. GLOBAL MAP
    fig, ax = plt.subplots(figsize=(12, 10))
    for i, (rid, rdata) in enumerate(rooms.items()):
        pts = np.array(rdata['position'])[:, [0, 2]]
        color = cmap(i % 12)
        if len(pts) >= 3:
            try:
                hull = ConvexHull(pts)
                ax.add_patch(Polygon(pts[hull.vertices], alpha=0.2, facecolor=color, edgecolor=color))
                cent = np.mean(pts, axis=0)
                ax.text(cent[0], cent[1], rid.upper(), fontsize=10, fontweight='bold', ha='center')
            except: pass
        ax.scatter(pts[:, 0], pts[:, 1], s=30, color=color, edgecolors='black', zorder=3)
    
    ax.set_aspect('equal')
    plt.savefig(os.path.join(output_dir, "global_topomap.png"), dpi=300, bbox_inches='tight')
    plt.close()

def process_scene(scene_id):
    scene_dir = os.path.join(MAPS_ROOT, scene_id)
    agent_map_dir = os.path.join(scene_dir, "agent_map_testing") # Standardizing name
    
    if os.path.exists(agent_map_dir): shutil.rmtree(agent_map_dir)
    os.makedirs(agent_map_dir)
    
    # Paths for individual scene files
    output_summary_json = os.path.join(agent_map_dir, "agent_map_summary.json")
    output_graph_pickle = os.path.join(agent_map_dir, "agent_nav_graph.pkl")
    output_graph_json = os.path.join(agent_map_dir, "agent_nav_graph.json")

    try:
        with open(COCO_CLASSES_PATH, "r") as f:
            classes = [line.strip().lower() for line in f.readlines()]
    except: classes = []

    pkl_files = [f for f in os.listdir(scene_dir) if f.endswith(".pkl")]
    objects_list = []
    node_positions = []
    
    for pkl in pkl_files:
        try:
            with open(os.path.join(scene_dir, pkl), 'rb') as f:
                obj = pickle.load(f)
                if not hasattr(obj, 'pcd') or len(np.asarray(obj.pcd.points)) == 0: continue
                
                label = classes[obj.class_id] if classes and 0 <= obj.class_id < len(classes) else "unknown"
                center = obj.pcd.get_center().tolist()
                
                obj_info = {
                    "id": str(obj.uid),
                    "label": label,
                    "category": label,
                    "position": center,
                    "file_path": pkl
                }
                objects_list.append(obj_info)
                node_positions.append(center)
        except: continue

    if not objects_list: return None, []

    # 1. HDBSCAN Clustering
    positions = np.array(node_positions)
    clusterer = HDBSCAN(min_cluster_size=MIN_ROOM_OBJECTS, cluster_selection_epsilon=ROOM_CLUSTER_RADIUS)
    cluster_labels = clusterer.fit_predict(positions)

    # 2. Build Graph & Prepare CSV Rows
    G = nx.Graph()
    detailed_rows = []
    for i, obj in enumerate(objects_list):
        rid = f"room_{cluster_labels[i]}" if cluster_labels[i] != -1 else "unclustered"
        obj["room_id"] = rid
        G.add_node(obj["id"], **obj)
        
        detailed_rows.append({
            "scene_id": scene_id, "cluster_id": rid, "object_id": obj["id"],
            "object_label": obj["label"], "pos_x": obj["position"][0], 
            "pos_y": obj["position"][1], "pos_z": obj["position"][2]
        })

    # 3. Build Edges (Topological)
    tree = KDTree(positions)
    for i, obj in enumerate(objects_list):
        indices = tree.query_ball_point(positions[i], r=MAX_CONNECTION_DIST)
        for j in indices:
            if i != j:
                dist = float(np.linalg.norm(positions[i] - positions[j]))
                G.add_edge(objects_list[i]["id"], objects_list[j]["id"], weight=dist)

    # --- SAVE SCENE-SPECIFIC FILES ---
    # agent_map_summary.json
    summary = {"scene_id": scene_id, "object_count": len(objects_list), "objects": objects_list}
    with open(output_summary_json, "w") as f:
        json.dump(summary, f, indent=2)
        
    # agent_nav_graph.pkl
    with open(output_graph_pickle, 'wb') as f:
        pickle.dump(G, f)
        
    # agent_nav_graph.json
    save_graph_to_json(G, output_graph_json)
    
    # Visualizations
    visualize_all(G, agent_map_dir)
    
    stats = {"scene_id": scene_id, "total_objects": len(objects_list), "clusters": len(set(cluster_labels))}
    return stats, detailed_rows

def main():
    scenes = [d for d in os.listdir(MAPS_ROOT) if os.path.isdir(os.path.join(MAPS_ROOT, d))]
    summary_stats, all_detailed = [], []
    
    for scene_id in tqdm(scenes, desc="Processing Scenes"):
        stat, details = process_scene(scene_id)
        if stat:
            summary_stats.append(stat)
            all_detailed.extend(details)

    # Save Global CSVs to MAPS_ROOT
    if summary_stats: pd.DataFrame(summary_stats).to_csv(os.path.join(MAPS_ROOT, "scene_summary_stats.csv"), index=False)
    if all_detailed: pd.DataFrame(all_detailed).to_csv(os.path.join(MAPS_ROOT, "detailed_object_cluster_map.csv"), index=False)
    
    print("\n✨ Process Complete: JSONs, Pickles, CSVs, and Maps generated.")

if __name__ == "__main__":
    main()