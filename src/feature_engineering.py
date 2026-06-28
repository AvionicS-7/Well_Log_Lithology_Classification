"""
Feature Engineering Module – FORCE 2020 Edition.
Creates geological and statistical features from raw FORCE well log measurements.
All features are computed well-by-well to prevent boundary / data leakage.

Column name changes vs. synthetic version
------------------------------------------
* DEPTH  → DEPTH_MD
* ILD    → RDEP  (deep resistivity)
"""

from typing import List
import numpy as np
import pandas as pd


def create_density_neutron_separation(
    df: pd.DataFrame,
    rhob_col: str = "RHOB",
    nphi_col: str = "NPHI",
) -> pd.DataFrame:
    """
    Creates density-neutron porosity separation features.
    The crossover of NPHI and RHOB-derived porosity is a classic gas / lithology indicator.

    Args:
        df (pd.DataFrame): Input DataFrame.
        rhob_col (str): Bulk density column name.
        nphi_col (str): Neutron porosity column name.

    Returns:
        pd.DataFrame: DataFrame with NPHI_RHOB_SEP and NPHI_RHOB_DIFF columns added.
    """
    df_feat = df.copy()
    if rhob_col in df_feat.columns and nphi_col in df_feat.columns:
        # Standard petrophysical crossover metric
        df_feat["NPHI_RHOB_SEP"]  = df_feat[nphi_col] - ((3.0 - df_feat[rhob_col]) / 2.0)
        df_feat["NPHI_RHOB_DIFF"] = df_feat[nphi_col] - df_feat[rhob_col]
    else:
        print(f"Warning: '{rhob_col}' or '{nphi_col}' not in DataFrame. Skipping.")
    return df_feat


def create_log_ratios(
    df: pd.DataFrame,
    num_col: str,
    den_col: str,
    col_name: str,
) -> pd.DataFrame:
    """
    Computes the ratio of two log curves, guarding against division by zero.

    Args:
        df (pd.DataFrame): Input DataFrame.
        num_col (str): Numerator column.
        den_col (str): Denominator column.
        col_name (str): Output column name.

    Returns:
        pd.DataFrame: DataFrame with the ratio column added.
    """
    df_feat = df.copy()
    if num_col in df_feat.columns and den_col in df_feat.columns:
        df_feat[col_name] = df_feat[num_col] / (df_feat[den_col].replace(0, np.nan) + 1e-9)
    else:
        print(f"Warning: '{num_col}' or '{den_col}' not found. Skipping '{col_name}'.")
    return df_feat


def create_depth_gradients(
    df: pd.DataFrame,
    col: str,
    depth_col: str = "DEPTH_MD",
    well_col: str = "WELL",
    prefix: str = "grad_",
) -> pd.DataFrame:
    """
    Computes dLog/dDepth (first derivative with respect to depth), well by well.
    The vectorised groupby.diff() approach avoids pandas apply() shape issues.

    Args:
        df (pd.DataFrame): Input DataFrame.
        col (str): Log column to differentiate.
        depth_col (str): Depth column.
        well_col (str): Well identifier column.
        prefix (str): Prefix for the new gradient column.

    Returns:
        pd.DataFrame: DataFrame with gradient column added.
    """
    df_feat = df.copy()
    if col not in df_feat.columns or depth_col not in df_feat.columns:
        print(f"Warning: '{col}' or '{depth_col}' not found. Skipping gradient.")
        return df_feat

    new_col = f"{prefix}{col}"

    if well_col in df_feat.columns:
        dy = df_feat.groupby(well_col)[col].diff()
        dx = df_feat.groupby(well_col)[depth_col].diff()
    else:
        dy = df_feat[col].diff()
        dx = df_feat[depth_col].diff()

    df_feat[new_col] = (dy / dx.replace(0, np.nan)).fillna(0)
    return df_feat


def create_rolling_statistics(
    df: pd.DataFrame,
    col: str,
    window_sizes: List[int] = None,
    well_col: str = "WELL",
) -> pd.DataFrame:
    """
    Computes rolling mean and standard deviation for a log (well-by-well).
    Captures local vertical sedimentary context.

    Args:
        df (pd.DataFrame): Input DataFrame.
        col (str): Log column.
        window_sizes (List[int]): Rolling window sizes in depth samples.
        well_col (str): Well identifier column.

    Returns:
        pd.DataFrame: DataFrame with rolling stat columns added.
    """
    df_feat = df.copy()
    if col not in df_feat.columns:
        print(f"Warning: '{col}' not in DataFrame. Skipping rolling stats.")
        return df_feat

    if window_sizes is None:
        window_sizes = [5, 11]

    for w in window_sizes:
        if well_col in df_feat.columns:
            df_feat[f"{col}_roll_mean_{w}"] = df_feat.groupby(well_col, group_keys=False)[col].apply(
                lambda x: x.rolling(window=w, center=True, min_periods=1).mean()
            )
            df_feat[f"{col}_roll_std_{w}"] = df_feat.groupby(well_col, group_keys=False)[col].apply(
                lambda x: x.rolling(window=w, center=True, min_periods=1).std().fillna(0)
            )
        else:
            df_feat[f"{col}_roll_mean_{w}"] = df_feat[col].rolling(w, center=True, min_periods=1).mean()
            df_feat[f"{col}_roll_std_{w}"] = df_feat[col].rolling(w, center=True, min_periods=1).std().fillna(0)

    return df_feat


def engineer_features_pipeline(
    df: pd.DataFrame,
    well_col: str = "WELL",
) -> pd.DataFrame:
    """
    Complete feature engineering pipeline for FORCE 2020 dataset.
    Creates geological, petrophysical and statistical features.
    """

    df_feat = df.copy()

    # ---------------------------------------------------
    # Density-Neutron Features
    # ---------------------------------------------------
    df_feat = create_density_neutron_separation(df_feat)

    # ---------------------------------------------------
    # Resistivity Ratios
    # ---------------------------------------------------
    df_feat = create_log_ratios(df_feat, "GR", "RDEP", "GR_RDEP_RATIO")
    df_feat = create_log_ratios(df_feat, "RDEP", "RMED", "RDEP_RMED_RATIO")
    df_feat = create_log_ratios(df_feat, "RDEP", "RSHA", "RDEP_RSHA_RATIO")
    df_feat = create_log_ratios(df_feat, "RMED", "RSHA", "RMED_RSHA_RATIO")

    # ---------------------------------------------------
    # Log Transform
    # ---------------------------------------------------
    if "RDEP" in df_feat.columns:
        df_feat["LOG_RDEP"] = np.log10(df_feat["RDEP"].clip(lower=0.1))

    if "RMED" in df_feat.columns:
        df_feat["LOG_RMED"] = np.log10(df_feat["RMED"].clip(lower=0.1))

    if "RSHA" in df_feat.columns:
        df_feat["LOG_RSHA"] = np.log10(df_feat["RSHA"].clip(lower=0.1))

    # ---------------------------------------------------
    # Density-Porosity Interaction
    # ---------------------------------------------------
    if "RHOB" in df_feat.columns and "NPHI" in df_feat.columns:

        df_feat["RHOB_NPHI_PRODUCT"] = (
            df_feat["RHOB"] * df_feat["NPHI"]
        )

        df_feat["RHOB_NPHI_RATIO"] = (
            df_feat["RHOB"] /
            (df_feat["NPHI"] + 1e-6)
        )
    # ---------------------------------------------------
    # Additional Petrophysical Interactions
    # ---------------------------------------------------

    df_feat["GR_RHOB_PRODUCT"] = (
        df_feat["GR"] *
        df_feat["RHOB"]
    )

    df_feat["GR_NPHI_PRODUCT"] = (
        df_feat["GR"] *
        df_feat["NPHI"]
    )
    # ---------------------------------------------------
    # PEF Interaction
    # ---------------------------------------------------
    if "PEF" in df_feat.columns:

        df_feat["PEF_RHOB_PRODUCT"] = (
            df_feat["PEF"] *
            df_feat["RHOB"]
        )
    if "DTC" in df_feat.columns:

            df_feat["DTC_RHOB_RATIO"] = (
                df_feat["DTC"] /
                (df_feat["RHOB"] + 1e-6)
            )

    # ---------------------------------------------------
    # SP Interaction
    # ---------------------------------------------------
    if "SP" in df_feat.columns:

        df_feat["SP_GR_RATIO"] = (
            df_feat["SP"] /
            (df_feat["GR"] + 1e-6)
        )

    # ---------------------------------------------------
    # Gradients
    # ---------------------------------------------------
    gradient_logs = [
        "GR",
        "RHOB",
        "NPHI",
        "DTC",
        "RDEP"
    ]

    for log in gradient_logs:

        if log in df_feat.columns:

            df_feat = create_depth_gradients(
                df_feat,
                log,
                well_col=well_col
            )

    # ---------------------------------------------------
    # Rolling Statistics
    # ---------------------------------------------------
    rolling_logs = [
        "GR",
        "RHOB",
        "NPHI",
        "RDEP",
        "DTC"
    ]

    for log in rolling_logs:

        if log in df_feat.columns:

            df_feat = create_rolling_statistics(
                df_feat,
                log,
                window_sizes=[5, 11],
                well_col=well_col
            )

    return df_feat


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    data = {
        "DEPTH_MD": [1000.0, 1001.0, 1002.0, 1003.0, 1004.0],
        "WELL":     ["W1"] * 5,
        "GR":       [40.0, 50.0, 60.0, 70.0, 80.0],
        "RHOB":     [2.60, 2.55, 2.50, 2.55, 2.60],
        "NPHI":     [0.10, 0.15, 0.20, 0.15, 0.10],
        "RDEP":     [10.0, 20.0, 30.0, 40.0, 50.0],
    }
    df = pd.DataFrame(data)
    df_out = engineer_features_pipeline(df)
    print(df_out.columns.tolist())
    print(df_out.head())
