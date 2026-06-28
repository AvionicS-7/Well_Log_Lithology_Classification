"""
Unit tests for feature engineering module.
"""

import os
import sys
import pytest
import numpy as np
import pandas as pd

# Add src to the path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.feature_engineering import (
    create_density_neutron_separation,
    create_log_ratios,
    create_depth_gradients,
    create_rolling_statistics,
    engineer_features_pipeline
)

@pytest.fixture
def sample_features_data():
    """
    Fixture providing sample data for feature engineering tests.
    """
    data = {
        'DEPTH': [100.0, 101.0, 102.0, 103.0, 104.0],
        'WELL': ['W1', 'W1', 'W1', 'W1', 'W1'],
        'GR': [40.0, 50.0, 60.0, 70.0, 80.0],
        'RHOB': [2.60, 2.50, 2.40, 2.50, 2.60],
        'NPHI': [0.10, 0.20, 0.30, 0.20, 0.10],
        'ILD': [10.0, 20.0, 0.0, 40.0, 50.0] # Has a 0.0 to test divide-by-zero
    }
    return pd.DataFrame(data)

def test_create_density_neutron_separation(sample_features_data):
    """
    Tests calculation of density-neutron separation.
    """
    df_sep = create_density_neutron_separation(sample_features_data)
    assert 'NPHI_RHOB_SEP' in df_sep.columns
    assert 'NPHI_RHOB_DIFF' in df_sep.columns
    
    # Check simple diff for row 0: NPHI (0.10) - RHOB (2.60) = -2.50
    assert df_sep.loc[0, 'NPHI_RHOB_DIFF'] == pytest.approx(-2.50)
    
    # Check crossover separation for row 0: NPHI (0.10) - ((3.0 - RHOB (2.60)) / 2.0)
    # 0.10 - (0.40 / 2.0) = 0.10 - 0.20 = -0.10
    assert df_sep.loc[0, 'NPHI_RHOB_SEP'] == pytest.approx(-0.10)

def test_create_log_ratios(sample_features_data):
    """
    Tests calculation of ratios and division safeguards.
    """
    df_ratio = create_log_ratios(sample_features_data, 'GR', 'ILD', 'GR_ILD_RATIO')
    assert 'GR_ILD_RATIO' in df_ratio.columns
    
    # Check valid ratio row 0: 40.0 / 10.0 = 4.0
    assert df_ratio.loc[0, 'GR_ILD_RATIO'] == pytest.approx(4.0)
    
    # Check safeguard on division by zero (row 2 ILD = 0.0): GR is 60.0, ILD is 0.0 + epsilon (1e-6)
    # Should not raise ZeroDivisionError and should be very large positive
    assert df_ratio.loc[2, 'GR_ILD_RATIO'] > 1e6

def test_create_depth_gradients(sample_features_data):
    """
    Tests gradient calculation dLog/dDepth.
    """
    df_grad = create_depth_gradients(sample_features_data, 'GR', depth_col='DEPTH')
    assert 'grad_GR' in df_grad.columns
    
    # GR increments by 10 per 1 unit of depth.
    # Row 1 gradient: (50.0 - 40.0) / (101.0 - 100.0) = 10.0
    assert df_grad.loc[1, 'grad_GR'] == pytest.approx(10.0)

def test_create_rolling_statistics(sample_features_data):
    """
    Tests rolling statistics within well groups.
    """
    # 3-point rolling mean (center=True, min_periods=1)
    # Row 1 GR roll mean of [40, 50, 60] is 50
    # Row 0 GR roll mean of [40, 50] (due to edges) is 45
    df_roll = create_rolling_statistics(sample_features_data, 'GR', window_sizes=[3])
    
    assert 'GR_roll_mean_3' in df_roll.columns
    assert 'GR_roll_std_3' in df_roll.columns
    
    assert df_roll.loc[0, 'GR_roll_mean_3'] == pytest.approx(45.0)
    assert df_roll.loc[1, 'GR_roll_mean_3'] == pytest.approx(50.0)

def test_engineer_features_pipeline(sample_features_data):
    """
    Tests end-to-end features pipeline.
    """
    df_out = engineer_features_pipeline(sample_features_data)
    
    expected_cols = [
        'NPHI_RHOB_SEP', 'NPHI_RHOB_DIFF', 'GR_ILD_RATIO', 
        'grad_GR', 'grad_RHOB', 'GR_roll_mean_5', 'GR_roll_std_5'
    ]
    for col in expected_cols:
        assert col in df_out.columns
