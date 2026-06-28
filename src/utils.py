"""
Utility functions for Well Log Lithology Classification project.
Includes directory setup and FORCE 2020 lithology class mappings.
Synthetic data generation has been removed in favour of the real FORCE 2020 dataset.
"""

import os
from typing import Dict, List

FORCE_RAW_FILE = "force_2020_train.csv"
FORCE_RAW_PATH = os.path.join("data", "raw", FORCE_RAW_FILE)

# -----------------------------------------------------------------------
# FORCE 2020 column aliases – canonical names used throughout the project
# -----------------------------------------------------------------------
DEPTH_COL  = "DEPTH_MD"
WELL_COL   = "WELL"
TARGET_COL = "FORCE_2020_LITHOFACIES_LITHOLOGY"

# Core well logs available (and used for ML features)
LOG_COLS = ["GR", "RHOB", "NPHI", "DTC", "RDEP"]
ALL_LOG_COLS = ["GR", "RHOB", "NPHI", "DTC", "RDEP", "RMED", "RSHA", "PEF", "DTS", "SP", "CALI", "DRHO", "DCAL", "ROP"]


def get_lithology_mapping() -> Dict[int, str]:
    """
    Returns the official FORCE 2020 lithofacies integer code → name mapping.
    Codes are the raw values stored in the FORCE_2020_LITHOFACIES_LITHOLOGY column.

    Returns:
        Dict[int, str]: Lithology code to string label.
    """
    return {
        30000: "Sandstone",
        65000: "Shale",
        65030: "Sandstone/Shale",
        70000: "Limestone",
        70032: "Chalk",
        74000: "Dolomite",
        80000: "Marl",
        86000: "Anhydrite",
        88000: "Halite",
        90000: "Coal",
        93000: "Tuff",
        99000: "Basement",
    }


def get_inverse_lithology_mapping() -> Dict[str, int]:
    """
    Returns the reverse mapping: lithology name → FORCE integer code.

    Returns:
        Dict[str, int]: String label to lithology code.
    """
    return {v: k for k, v in get_lithology_mapping().items()}


def get_lithology_colors() -> Dict[int, str]:
    """
    Returns a colour map keyed on FORCE 2020 lithology codes.
    Colours follow the Norwegian Petroleum Directorate (NPD) standard palette.

    Returns:
        Dict[int, str]: Lithology code to hex colour string.
    """
    return {
        30000: "#FFFF80",  # Sandstone – yellow
        65000: "#A6A6A6",  # Shale – grey
        65030: "#C8C870",  # Sandstone/Shale – olive
        70000: "#80B3FF",  # Limestone – light blue
        70032: "#E0E0FF",  # Chalk – lavender
        74000: "#D9B3FF",  # Dolomite – light purple
        80000: "#99CCFF",  # Marl – pale blue
        86000: "#FF99CC",  # Anhydrite – pink
        88000: "#99FFCC",  # Halite – mint
        90000: "#333333",  # Coal – dark grey
        93000: "#FF6666",  # Tuff – salmon
        99000: "#8B0000",  # Basement – dark red
    }


def setup_directories(base_path: str = ".") -> None:
    """
    Creates the required folder structure for the project.

    Args:
        base_path (str): Root directory of the project.
    """
    dirs = [
        os.path.join(base_path, "data", "raw"),
        os.path.join(base_path, "data", "processed"),
        os.path.join(base_path, "models"),
        os.path.join(base_path, "reports", "figures"),
        os.path.join(base_path, "notebooks"),
        os.path.join(base_path, "app"),
        os.path.join(base_path, "tests"),
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)


if __name__ == "__main__":
    print("Setting up project directories …")
    setup_directories()
    print("FORCE 2020 Lithology Mapping:")
    for code, name in get_lithology_mapping().items():
        print(f"  {code}: {name}")
