import matplotlib.pyplot as plt
import networkx as nx
import matplotlib.patches as mpatches
import numpy as np
import os

def generate_methodology_graph_pro(output_path):
    G = nx.Graph()

    # 1. Daten-Definition (Nodes mit expliziten Räumen für Edge-Logik)
    # Format: (ID, Label, Kategorie, Raum, Seed-Position)
    nodes = [
        (1, "Sofa", "furniture", "living", (0, 2)),
        (2, "Table", "furniture", "living", (1.2, 1.8)),
        (3, "TV", "appliance", "living", (0.2, 3.2)),
        (4, "Chair", "furniture", "living", (1.8, 2.5)),
        (5, "Fridge", "appliance", "kitchen", (4.5, 2.5)),
        (6, "Sink", "plumbing", "kitchen", (5.5, 2.0)),
        (7, "Cabinet", "furniture", "kitchen", (5.0, 3.2)),
        (8, "Counter", "furniture", "kitchen", (4.2, 1.2)),
        (9, "Toilet", "plumbing", "bath", (5.5, -1.2)),
        (10, "Sink", "plumbing", "bath", (4.5, -1.5)),
        (11, "Bed", "furniture", "bedroom", (0.2, -1.2)),
        (12, "Cabinet", "furniture", "bedroom", (1.2, -2.0)),
        (13, "Door", "structure", "transition", (2.8, 1.5)),
        (14, "Door", "structure", "transition", (3.2, -0.5))
    ]

    for nid, label, cat, room, pos in nodes:
        G.add_node(nid, label=label, category=cat, room=room, seed_pos=pos)

    # 2. Kanten-Definition mit Gewichtung
    # Stark (2.0): Gleicher Raum | Schwach (0.5): Raumübergreifend/Tür
    edges = [
        (1, 2), (1, 3), (2, 4), (2, 13), (3, 13),
        (5, 6), (5, 7), (6, 7), (6, 8), (13, 8), (5, 13),
        (9, 10), (10, 14), (6, 14),
        (11, 12), (11, 14), (1, 11)
    ]

    for u, v in edges:
        # Bestimme Gewichtung basierend auf Raumzugehörigkeit
        weight = 2.5 if G.nodes[u]['room'] == G.nodes[v]['room'] else 0.8
        G.add_edge(u, v, weight=weight)

    # 3. Layout & Styling
    color_palette = {
        "furniture": "#3498DB",   # Professional Blue
        "appliance": "#E67E22",   # Warning Orange
        "structure": "#95A5A6",   # Neutral Gray
        "plumbing": "#1ABC9C"     # Clean Teal
    }

    # Nutze die 'weight' Eigenschaft für das Spring-Layout
    fixed_positions = {n: G.nodes[n]['seed_pos'] for n in G.nodes}
    pos = nx.spring_layout(G, pos=fixed_positions, k=1.4, iterations=100, 
                           weight='weight', seed=42)

    fig, ax = plt.subplots(figsize=(11, 9))
    fig.patch.set_facecolor('white')

    # 4. Drawing: Edges (Stärke variiert nach Gewicht)
    all_weights = [G[u][v]['weight'] for u, v in G.edges()]
    nx.draw_networkx_edges(G, pos, edge_color='#888888', alpha=0.7, 
                           width=all_weights, style='solid', ax=ax)

    # 5. Drawing: Nodes
    node_colors = [color_palette[G.nodes[n]['category']] for n in G.nodes]
    nx.draw_networkx_nodes(G, pos, node_size=2400, node_color=node_colors, 
                           edgecolors='white', linewidths=2.5, alpha=1.0, ax=ax)

    # 6. Drawing: Labels (mit leichtem Schatten-Effekt/sauberem Font)
    labels = {n: G.nodes[n]['label'] for n in G.nodes}
    nx.draw_networkx_labels(G, pos, labels, font_size=10, font_weight='bold', 
                            font_color='white', font_family='sans-serif')

    # 7. Legend & Finishing
    legend_patches = [mpatches.Patch(color=color, label=cat.title()) 
                      for cat, color in color_palette.items()]
    legend = plt.legend(handles=legend_patches, loc='lower center', ncol=4, 
                        bbox_to_anchor=(0.5, -0.05), frameon=True, fontsize=11,
                        edgecolor='#BDC3C7')
    legend.get_frame().set_linewidth(0.8)

    # plt.title("Methodology: Abstract Semantic Graph Representation", 
    #           fontsize=16, fontweight='bold', pad=25, family='sans-serif')
    
    plt.axis('off')
    plt.tight_layout()

    # Save as PDF
    plt.savefig(output_path, format='pdf', bbox_inches='tight', dpi=300)
    plt.close()

if __name__ == "__main__":
    output_path = "/workspace/data/plots_for_thesis/methods_representation/semantic_graph_vFinal.pdf"
    
    # if path doesnt exist, create it
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    generate_methodology_graph_pro(output_path)