"""
Unit tests for data loader module.
"""

import os
import sys
import tempfile
import pytest
import pandas as pd

# Add src to the path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_csv

def test_load_csv_success():
    """
    Tests loading a valid CSV file.
    """
    # Create temporary CSV
    df_expected = pd.DataFrame({'DEPTH': [100.0, 101.0], 'GR': [45.0, 50.0]})
    
    with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as tmp:
        df_expected.to_csv(tmp.name, index=False)
        tmp_path = tmp.name
        
    try:
        df_loaded = load_csv(tmp_path)
        assert df_loaded.shape == (2, 2)
        assert list(df_loaded.columns) == ['DEPTH', 'GR']
        assert df_loaded.loc[0, 'GR'] == 45.0
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

def test_load_csv_file_not_found():
    """
    Tests that FileNotFoundError is raised for non-existent files.
    """
    with pytest.raises(FileNotFoundError):
        load_csv("non_existent_file_path_12345.csv")

def test_load_csv_empty_file():
    """
    Tests that ValueError is raised for an empty CSV file.
    """
    with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as tmp:
        tmp_path = tmp.name
        
    try:
        with pytest.raises(ValueError):
            load_csv(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
