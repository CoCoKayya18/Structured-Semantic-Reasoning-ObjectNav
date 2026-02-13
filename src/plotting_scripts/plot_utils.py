import seaborn as sns
import matplotlib.pyplot as plt
import os

# --- GLOBAL CONFIGURATION ---
GLOBAL_PLOTTING_STYLE = {
    "style": "whitegrid",
    "context": "paper",
    "palette": "pastel", 
    "width": 0.25,            # Fixes the "fat" boxes/bars
    "font_scale": 1.2,
    "show_title": False       # Toggle for Thesis vs. Debug
}

def apply_global_style():
    """Applies the cohesive look to the current environment."""
    sns.set_theme(
        style=GLOBAL_PLOTTING_STYLE["style"],
        context=GLOBAL_PLOTTING_STYLE["context"],
        font_scale=GLOBAL_PLOTTING_STYLE["font_scale"]
    )
    plt.rcParams['figure.figsize'] = (10, 6)

def get_palette():
    return sns.color_palette(GLOBAL_PLOTTING_STYLE["palette"])

def finalize_plot(ax, title, xlabel, ylabel, output_path=None):
    """
    Standardizes labels and handles title visibility.
    Saves BOTH .png and .pdf if output_path is provided.
    """
    if GLOBAL_PLOTTING_STYLE["show_title"]:
        ax.set_title(title, fontweight='bold', pad=20)
    
    ax.set_xlabel(xlabel, fontweight='semibold')
    ax.set_ylabel(ylabel, fontweight='semibold')
    
    sns.despine()
    
    if output_path:
        plt.tight_layout()
        # Save PNG for quick viewing
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        
        # Automatically save a PDF version for LaTeX
        pdf_path = os.path.splitext(output_path)[0] + ".pdf"
        plt.savefig(pdf_path, bbox_inches='tight')
        
        plt.close()