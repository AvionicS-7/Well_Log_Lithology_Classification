"""
Visualization Module.
Provides professional plots for well log interpretation, model performance,
and feature correlations.
"""

from typing import List, Dict, Any
import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

def get_lithology_color_map() -> Dict[str, str]:
    """
    Returns standard petrophysical color mappings for lithologies.
    """
    return {
        'Sandstone': '#ffff80', # Yellow
        'Shale': '#a6a6a6',     # Grey
        'Limestone': '#80b3ff', # Light Blue
        'Dolomite': '#d9b3ff',  # Light Purple
        'Unknown': '#ffffff'    # White
    }

def get_lithology_code_colors() -> Dict[int, str]:
    """
    Returns mapping from numerical lithology codes to colors.
    """
    return {
        30000:"#F4D03F",
        65000:"#7F8C8D",
        65030:"#AAB7B8",
        70000:"#5DADE2",
        70032:"#85C1E9",
        74000:"#BB8FCE",
        80000:"#45B39D",
        86000:"#F1948A",
        88000:"#F5CBA7",
        90000:"#17202A",
        93000:"#DC7633",
        99000:"#000000"
    }

def well_log_tracks(df: pd.DataFrame, 
                    depth_col: str = 'DEPTH_MD', 
                    logs: List[str] = None, 
                    lithology_col: str = None, 
                    pred_lithology_col: str = None) -> plt.Figure:
    """
    Plots a multi-track well log display.
    Includes tracks for GR, Resistivity (ILD), Density-Neutron overlay, Sonic (DTC),
    and actual/predicted lithology tracks.
    
    Args:
        df (pd.DataFrame): DataFrame containing well log data. Should be filtered for a single well.
        depth_col (str): Depth column name.
        logs (List[str]): Logs to plot in numeric tracks.
        lithology_col (str): Column name containing actual lithology labels/codes.
        pred_lithology_col (str): Column name containing predicted lithology labels/codes.
        
    Returns:
        plt.Figure: Matplotlib figure object.
    """
    # Sort by depth to ensure correct plotting
    df_sorted = df.sort_values(by=depth_col)
    depth = df_sorted[depth_col].values
    
    if logs is None:
        logs = ['GR', 'RDEP', 'RHOB', 'NPHI', 'DTC']
        
    # Determine number of tracks
    num_tracks = len(logs)
    if 'RHOB' in logs and 'NPHI' in logs:
        # Overlay track: NPHI and RHOB will be plotted together, reducing tracks by 1
        overlay_track = True
        num_tracks -= 1
    else:
        overlay_track = False
        
    if lithology_col is not None:
        num_tracks += 1
    if pred_lithology_col is not None:
        num_tracks += 1
        
    # Setup subplots
    fig, axes = plt.subplots(1, num_tracks, figsize=(3 * num_tracks, 10), sharey=True)
    if num_tracks == 1:
        axes = [axes]
        
    track_idx = 0
    
    # Track 1: Gamma Ray (GR)
    if 'GR' in logs:
        ax = axes[track_idx]
        ax.plot(df_sorted['GR'], depth, color='green', linewidth=1.2)
        ax.set_xlabel('Gamma Ray (API)', color='green')
        ax.set_xlim(0, 150)
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.xaxis.set_label_position('top')
        ax.xaxis.tick_top()
        track_idx += 1
        
    # Track 2: Resistivity (ILD)
    if 'RDEP' in logs:
        ax = axes[track_idx]
        ax.semilogx(df_sorted['RDEP'], depth, color='red', linewidth=1.2)
        ax.set_xlabel('Resistivity (ohm.m)', color='red')
        ax.set_xlim(0.2, 2000)
        ax.grid(True, which='both', linestyle='--', alpha=0.5)
        ax.xaxis.set_label_position('top')
        ax.xaxis.tick_top()
        track_idx += 1
        
    # Track 3: Density-Neutron Overlay
    if overlay_track:
        ax = axes[track_idx]
        
        # Plot Density (RHOB) on left axis
        line_rhob = ax.plot(df_sorted['RHOB'], depth, color='red', label='RHOB', linewidth=1.2)
        ax.set_xlabel('Density (g/cm³)', color='red')
        ax.set_xlim(1.95, 2.95)
        ax.xaxis.set_label_position('top')
        ax.xaxis.tick_top()
        
        # Plot Neutron (NPHI) on overlay axis (reversed scale)
        ax_nphi = ax.twiny()
        line_nphi = ax_nphi.plot(df_sorted['NPHI'], depth, color='blue', linestyle='--', label='NPHI', linewidth=1.2)
        ax_nphi.set_xlabel('Neutron Porosity (v/v)', color='blue')
        ax_nphi.set_xlim(0.45, -0.15) # Standard petrophysical reversal
        ax_nphi.xaxis.set_label_position('top')
        ax_nphi.xaxis.tick_top()
        
        # Shading crossover (Sandstone/Carbonate vs Shale crossover indicator)
        # We can shade areas where NPHI is lower/higher than scaled RHOB
        # Scaled RHOB = (RHOB - 1.95) / (2.95 - 1.95) -> 0 to 1
        # Scaled NPHI = (NPHI - (-0.15)) / (0.45 - (-0.15)) -> 0 to 1
        # Let's keep it clean without shading or simple grid
        ax.grid(True, linestyle='--', alpha=0.5)
        track_idx += 1
    else:
        # Separate tracks if not overlaying
        if 'RHOB' in logs:
            ax = axes[track_idx]
            ax.plot(df_sorted['RHOB'], depth, color='red', linewidth=1.2)
            ax.set_xlabel('Density (g/cm³)', color='red')
            ax.set_xlim(1.95, 2.95)
            ax.grid(True, linestyle='--', alpha=0.5)
            ax.xaxis.set_label_position('top')
            ax.xaxis.tick_top()
            track_idx += 1
        if 'NPHI' in logs:
            ax = axes[track_idx]
            ax.plot(df_sorted['NPHI'], depth, color='blue', linewidth=1.2)
            ax.set_xlabel('Neutron Porosity (v/v)', color='blue')
            ax.set_xlim(0.45, -0.15)
            ax.grid(True, linestyle='--', alpha=0.5)
            ax.xaxis.set_label_position('top')
            ax.xaxis.tick_top()
            track_idx += 1
            
    # Track 4: Sonic (DTC)
    if 'DTC' in logs:
        ax = axes[track_idx]
        ax.plot(df_sorted['DTC'], depth, color='purple', linewidth=1.2)
        ax.set_xlabel('Sonic (µs/ft)', color='purple')
        ax.set_xlim(140, 40) # Sonic scales are traditionally reversed
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.xaxis.set_label_position('top')
        ax.xaxis.tick_top()
        track_idx += 1
        
    # Helper to plot lithology strip
    def _plot_lith_strip(ax, labels_or_codes, title):
        ax.set_xlim(0, 1)
        ax.set_xlabel(title, color='black')
        ax.xaxis.set_label_position('top')
        ax.xaxis.tick_top()
        ax.set_xticks([])
        
        # Map values to colors
        colors_dict = get_lithology_code_colors()
        
        # In case the labels are already string labels
        str_color_map = get_lithology_color_map()
        
        # Fill colors between depth intervals
        for i in range(len(depth) - 1):
            val = labels_or_codes[i]
            # Get color
            if isinstance(val, (int, np.integer)):
                c = colors_dict.get(int(val), '#ffffff')
            else:
                c = str_color_map.get(str(val), '#ffffff')
                
            ax.fill_betweenx([depth[i], depth[i+1]], 0, 1, color=c)
            
        # Draw borders
        ax.axvline(0, color='black', linewidth=1.0)
        ax.axvline(1, color='black', linewidth=1.0)
        
    # Track 5: Actual Lithology
    if lithology_col is not None:
        ax = axes[track_idx]
        _plot_lith_strip(ax, df_sorted[lithology_col].values, 'Actual Lith')
        track_idx += 1
        
    # Track 6: Predicted Lithology
    if pred_lithology_col is not None:
        ax = axes[track_idx]
        _plot_lith_strip(ax, df_sorted[pred_lithology_col].values, 'Predicted Lith')
        track_idx += 1
        
    # General formatting
    axes[0].set_ylabel('Depth (m)')
    plt.gca().invert_yaxis() # Depth increases downwards
    plt.tight_layout()
    
    # Add a custom legend for lithology classes
    lith_colors = get_lithology_color_map()
    patches = [plt.Rectangle((0, 0), 1, 1, facecolor=color, edgecolor='black') 
               for color in lith_colors.values() if color != '#ffffff']
    labels = [name for name, color in lith_colors.items() if color != '#ffffff']
    fig.legend(patches, labels, loc='lower center', ncol=len(labels), bbox_to_anchor=(0.5, -0.05))
    
    os.makedirs("reports/figures", exist_ok=True)

    fig.savefig(
        "reports/figures/well_log_tracks.png",
        dpi=300,
        bbox_inches="tight"
    )

    return fig

def correlation_heatmap(df: pd.DataFrame, cols: List[str]) -> plt.Figure:
    """
    Plots a Pearson correlation heatmap for selected logs/features.
    
    Args:
        df (pd.DataFrame): Input DataFrame.
        cols (List[str]): Columns to include in the correlation matrix.
        
    Returns:
        plt.Figure: Matplotlib figure.
    """
    fig, ax = plt.subplots(figsize=(10,8))
    corr = df[cols].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", vmin=-1, vmax=1, ax=ax, square=True)
    ax.set_title("Log Feature Correlations")
    plt.tight_layout()

    os.makedirs("reports/figures", exist_ok=True)

    fig.savefig(
    "reports/figures/correlation_heatmap.png",
    dpi=300,
    bbox_inches="tight"
    )

    return fig

def feature_importance_plot(model: Any, feature_names: List[str]) -> plt.Figure:
    """
    Plots a feature importance bar chart for a trained model (Random Forest, XGBoost, etc.).
    
    Args:
        model (Any): Trained classifier that exposes `feature_importances_`.
        feature_names (List[str]): Names of the features.
        
    Returns:
        plt.Figure: Matplotlib figure.
    """
    fig, ax = plt.subplots(figsize=(10,8))    
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'named_steps') and 'classifier' in model.named_steps and hasattr(model.named_steps['classifier'], 'coef_'):
        # For Logistic Regression, we can plot average absolute coefficients
        importances = np.mean(np.abs(model.named_steps['classifier'].coef_), axis=0)
    elif hasattr(model, 'coef_'):
        importances = np.mean(np.abs(model.coef_), axis=0)
    else:
        print("Model does not have feature importances or coefficients.")
        # Return blank figure
        return fig
        
    indices = np.argsort(importances)
    
    ax.barh(range(len(indices)), importances[indices], color='skyblue', edgecolor='grey')
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] for i in indices])
    ax.set_xlabel('Relative Importance')
    ax.set_title('Feature Importance')
    plt.tight_layout()

    os.makedirs("reports/figures", exist_ok=True)

    fig.savefig(
    "reports/figures/feature_importance.png",
    dpi=300,
    bbox_inches="tight"
    )

    return fig

def confusion_matrix_plot(cm: np.ndarray, labels: List[str]) -> plt.Figure:
    """
    Plots a confusion matrix using a Seaborn heatmap.
    
    Args:
        cm (np.ndarray): Confusion matrix.
        labels (List[str]): Class labels.
        
    Returns:
        plt.Figure: Matplotlib figure.
    """
    fig, ax = plt.subplots(figsize=(8, 7))
    # Normalize by row (actual class)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Format labels inside cells (Count and Percentage)
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)"
            
    sns.heatmap(cm, annot=annot, fmt='', cmap='Blues', xticklabels=labels, yticklabels=labels, ax=ax, cbar=False)
    ax.set_ylabel('Actual Lithology')
    ax.set_xlabel('Predicted Lithology')
    ax.set_title('Confusion Matrix')
    plt.tight_layout()

    os.makedirs("reports/figures", exist_ok=True)

    fig.savefig(
        "reports/figures/confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    return fig    
    
    