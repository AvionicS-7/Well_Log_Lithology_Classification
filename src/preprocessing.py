"""
Preprocessing Module – FORCE 2020 Edition.
Handles cleaning, invalid-value replacement, feature selection, and
spatial / well-based data splitting for the FORCE 2020 dataset.

Key differences from the synthetic version
-------------------------------------------
* Depth column renamed from DEPTH → DEPTH_MD
* Resistivity column renamed from ILD → RDEP
* Target column is FORCE_2020_LITHOFACIES_LITHOLOGY (raw integer codes)
* Additional FORCE-specific null sentinels added
"""

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd


def replace_invalid_values(
    df: pd.DataFrame,
    null_values: List[float] = None,
    bounds: Dict[str, Tuple[float, float]] = None,
) -> pd.DataFrame:
    """
    Replaces null indicators (e.g. -999.25) and physically impossible values with NaN.

    Args:
        df (pd.DataFrame): Input well log DataFrame.
        null_values (List[float]): Null placeholder sentinels used in the raw data.
        bounds (Dict[str, Tuple[float, float]]): Per-column (min, max) physical bounds.

    Returns:
        pd.DataFrame: Cleaned DataFrame.
    """
    df_clean = df.copy()

    # Standard FORCE 2020 / LAS null sentinels
    if null_values is None:
        null_values = [-999.25, -999.0, -9999.0, -9999, 9999.0, 9999]

    for val in null_values:
        df_clean = df_clean.replace(val, np.nan)

    # Physical log bounds – columns that don't exist are skipped gracefully
    if bounds is None:
        bounds = {
            "GR":   (0.0,   300.0),    # Gamma Ray (API)
            "RHOB": (1.5,   3.2),      # Bulk Density (g/cm³)
            "NPHI": (-0.05, 0.60),     # Neutron Porosity (v/v)
            "DTC":  (30.0,  250.0),    # Sonic (µs/ft) – wider for soft sediments
            "DTS":  (40.0,  500.0),    # Shear Sonic (µs/ft)
            "RDEP": (0.1,   2000.0),   # Deep Resistivity (ohm·m) – was ILD
            "RMED": (0.1,   2000.0),   # Medium Resistivity
            "RSHA": (0.1,   2000.0),   # Shallow Resistivity
            "PEF":  (0.0,   10.0),     # Photoelectric Factor (b/e)
            "DRHO": (-0.5,  0.5),      # Density Correction (g/cm³)
            "CALI": (5.0,   20.0),     # Caliper (inches)
        }

    for col, (lo, hi) in bounds.items():
        if col in df_clean.columns:
            mask = (df_clean[col] < lo) | (df_clean[col] > hi)
            df_clean.loc[mask, col] = np.nan

    return df_clean


def clean_missing_values(
    df: pd.DataFrame,
    strategy: str = "interpolate",
    cols_to_impute: List[str] = None,
    depth_col: str = "DEPTH_MD",
    target_col: str = "FORCE_2020_LITHOFACIES_LITHOLOGY",
) -> pd.DataFrame:
    """
    Imputes missing NaN values in the DataFrame.

    Args:
        df (pd.DataFrame): Input DataFrame.
        strategy (str): 'median', 'mean', or 'interpolate' (default).
        cols_to_impute (List[str]): Columns to impute; defaults to numeric columns
            excluding depth and the target.
        depth_col (str): Depth column name – excluded from imputation.
        target_col (str): Target label column – excluded from imputation.

    Returns:
        pd.DataFrame: DataFrame with imputed values.
    """
    df_imputed = df.copy()

    if cols_to_impute is None:
        cols_to_impute = df_imputed.select_dtypes(include=[np.number]).columns.tolist()
        for excl in [depth_col, target_col, "FORCE_2020_LITHOFACIES_CONFIDENCE"]:
            if excl in cols_to_impute:
                cols_to_impute.remove(excl)

    for col in cols_to_impute:
        if col not in df_imputed.columns:
            continue
        if strategy == "mean":
            df_imputed[col] = df_imputed[col].fillna(df_imputed[col].mean())
        elif strategy == "median":
            df_imputed[col] = df_imputed[col].fillna(df_imputed[col].median())
        elif strategy == "interpolate":
            df_imputed[col] = (
                df_imputed[col].interpolate(method="linear").ffill().bfill()
            )
        else:
            raise ValueError(f"Unknown imputation strategy: '{strategy}'")

    return df_imputed


def select_log_features(
    df: pd.DataFrame,
    features: List[str],
    depth_col: str = "DEPTH_MD",
    target_col: str = "FORCE_2020_LITHOFACIES_LITHOLOGY",
) -> pd.DataFrame:
    """
    Selects specific log feature columns, always preserving context columns.

    Args:
        df (pd.DataFrame): Input DataFrame.
        features (List[str]): Feature columns to keep.
        depth_col (str): Name of the depth column.
        target_col (str): Name of the target column.

    Returns:
        pd.DataFrame: Sliced DataFrame.
    """
    context_cols = [depth_col, "WELL", target_col]
    cols_to_keep = [c for c in context_cols if c in df.columns]
    for f in features:
        if f in df.columns and f not in cols_to_keep:
            cols_to_keep.append(f)
    return df[cols_to_keep]


def train_test_split_by_well(
    df: pd.DataFrame,
    well_col: str = "WELL",
    test_wells: List[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Splits data into train / test sets by holding entire wells out.
    This prevents data leakage caused by depth autocorrelation.

    Args:
        df (pd.DataFrame): Input DataFrame.
        well_col (str): Column containing well identifiers.
        test_wells (List[str]): Wells to place in the test set.
            If None, the last well (alphabetically) is used.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: (train_df, test_df).
    """
    if well_col not in df.columns:
        raise ValueError(f"Well column '{well_col}' not found in DataFrame.")

    all_wells = df[well_col].unique()

    if test_wells is None:
        test_wells = [sorted(all_wells)[-1]]

    missing = [w for w in test_wells if w not in all_wells]
    if missing:
        raise ValueError(
            f"Test wells {missing} not found. Available: {sorted(all_wells)}"
        )

    train_df = df[~df[well_col].isin(test_wells)].copy()
    test_df  = df[ df[well_col].isin(test_wells)].copy()
    return train_df, test_df


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    data = {
        "DEPTH_MD": [1000.0, 1001.0, 1002.0, 1000.0, 1001.0],
        "WELL":     ["W1", "W1", "W1", "W2", "W2"],
        "GR":       [45.0, -999.25, 52.0, 120.0, 350.0],
        "RHOB":     [2.65, 2.62, np.nan, 2.45, 2.47],
        "FORCE_2020_LITHOFACIES_LITHOLOGY": [30000, 30000, 65000, 65000, 65000],
    }
    df = pd.DataFrame(data)
    print("Original:\n", df)

    df2 = replace_invalid_values(df)
    print("\nAfter replace_invalid_values:\n", df2)

    df3 = clean_missing_values(df2)
    print("\nAfter clean_missing_values:\n", df3)

    tr, te = train_test_split_by_well(df3, test_wells=["W2"])
    print(f"\nTrain: {len(tr)} rows, Test: {len(te)} rows")
