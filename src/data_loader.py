"""
Data Loader Module.
Provides functions for loading well log datasets from files.
"""

import os
import pandas as pd

def load_csv(path: str, sep: str = ',') -> pd.DataFrame:
    """
    Loads a well log CSV file into a pandas DataFrame.
    
    Args:
        path (str): The absolute or relative path to the CSV file.
        sep (str): The column separator (delimiter). Default is ','.
        
    Returns:
        pd.DataFrame: The loaded dataset.
        
    Raises:
        FileNotFoundError: If the file does not exist at the specified path.
        ValueError: If the file is empty or is not a valid CSV.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"No file found at path: {path}")
        
    try:
        df = pd.read_csv(path, sep=sep)
        if df.empty:
            raise ValueError(f"The loaded file is empty: {path}")
        return df
    except Exception as e:
        raise ValueError(f"Failed to parse CSV file: {path}. Error: {str(e)}")

if __name__ == "__main__":
    # Example usage:
    temp_path = "temp_well_data.csv"
    print("Generating temporary data for demo...")
    df_gen = pd.DataFrame({'DEPTH': [100.0, 101.0], 'GR': [45.0, 50.0]})
    df_gen.to_csv(temp_path, index=False)
    
    print(f"Loading data from {temp_path}...")
    try:
        df_loaded = load_csv(temp_path)
        print(f"Success! Loaded DataFrame of shape: {df_loaded.shape}")
        print(df_loaded.head(2))
    except Exception as err:
        print(f"Error occurred: {err}")
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
            print("Cleaned up temporary file.")
