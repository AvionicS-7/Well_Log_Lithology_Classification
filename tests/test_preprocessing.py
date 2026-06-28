"""
Unit tests for preprocessing module.
"""

import os
import sys
import pytest
import numpy as np
import pandas as pd

# Add src to the path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing import replace_invalid_values, clean_missing_values, select_log_features, train_test_split_by_well

@pytest.fixture
def sample_well_data():
    """
    Fixture providing sample data for preprocessing tests.
    """
    data = {
        'DEPTH': [100.0, 101.0, 102.0, 100.0, 101.0, 102.0],
        'WELL': ['W1', 'W1', 'W1', 'W2', 'W2', 'W2'],
        'GR': [45.0, -999.25, 52.0, 120.0, 115.0, 450.0], # -999.25 is null, 450 is out of bounds
        'RHOB': [2.65, 2.62, np.nan, 2.45, 2.47, 2.44],
        'LITHOLOGY': [0, 0, 0, 1, 1, 1]
    }
    return pd.DataFrame(data)

def test_replace_invalid_values(sample_well_data):
    """
    Tests replacing invalid null placeholders and out of bounds values with NaN.
    """
    df_cleaned = replace_invalid_values(sample_well_data)
    
    # Check that -999.25 is now NaN
    assert pd.isna(df_cleaned.loc[1, 'GR'])
    
    # Check that 450.0 (out of bounds for GR) is now NaN
    assert pd.isna(df_cleaned.loc[5, 'GR'])
    
    # Check that valid values (like 45.0) are preserved
    assert df_cleaned.loc[0, 'GR'] == 45.0

def test_clean_missing_values(sample_well_data):
    """
    Tests imputing missing values.
    """
    # Replace invalid first
    df_replaced = replace_invalid_values(sample_well_data)
    
    # Run imputation with median strategy
    df_imputed = clean_missing_values(df_replaced, strategy='median')
    
    # Ensure no NaNs remain in GR and RHOB
    assert not df_imputed['GR'].isna().any()
    assert not df_imputed['RHOB'].isna().any()
    
    # Run imputation with interpolate strategy
    df_interpolated = clean_missing_values(df_replaced, strategy='interpolate')
    # Row 1 GR was NaN. Interpolating between 45.0 and 52.0 should yield 48.5
    assert df_interpolated.loc[1, 'GR'] == pytest.approx(48.5)

def test_select_log_features(sample_well_data):
    """
    Tests feature selection while preserving depth/well columns.
    """
    features = ['GR']
    df_selected = select_log_features(sample_well_data, features)
    
    # Check columns
    assert 'GR' in df_selected.columns
    assert 'DEPTH' in df_selected.columns
    assert 'WELL' in df_selected.columns
    assert 'LITHOLOGY' in df_selected.columns
    assert 'RHOB' not in df_selected.columns

def test_train_test_split_by_well(sample_well_data):
    """
    Tests splitting by keeping wells separate.
    """
    train, test = train_test_split_by_well(sample_well_data, well_col='WELL', test_wells=['W2'])
    
    # Check shapes and contents
    assert train['WELL'].unique().tolist() == ['W1']
    assert test['WELL'].unique().tolist() == ['W2']
    assert len(train) == 3
    assert len(test) == 3
    
    # Verify raises error for missing well
    with pytest.raises(ValueError):
        train_test_split_by_well(sample_well_data, well_col='WELL', test_wells=['W3'])
