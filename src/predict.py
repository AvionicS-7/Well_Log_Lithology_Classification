"""
Prediction Module.
Handles loading trained models, generating lithology predictions on unseen data,
and exporting results.
"""

import os
from typing import Any
import joblib
import numpy as np
import pandas as pd
try:
    from src.utils import get_lithology_mapping
except ImportError:
    from utils import get_lithology_mapping


def load_model(path: str) -> Any:
    """
    Loads a saved model or pipeline from disk.
    
    Args:
        path (str): Path to the saved model file.
        
    Returns:
        Any: The loaded model/pipeline.
        
    Raises:
        FileNotFoundError: If the model file is not found.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found at path: {path}")
        
    model = joblib.load(path)
    print(f"Model successfully loaded from: {path}")
    return model

def predict_lithology(model: Any, X: pd.DataFrame) -> np.ndarray:
    """
    Predicts lithology class codes using a loaded model.
    
    Args:
        model (Any): Loaded model/pipeline.
        X (pd.DataFrame): DataFrame containing features matching training columns.
        
    Returns:
        np.ndarray: Predicted lithology codes.
    """
    predictions = model.predict(X)
    return predictions

def save_predictions(predictions: np.ndarray, 
                     df: pd.DataFrame, 
                     output_path: str,
                     pred_code_col: str = 'PRED_LITHOLOGY_CODE',
                     pred_label_col: str = 'PRED_LITHOLOGY') -> None:
    """
    Appends predictions and their string labels to the original DataFrame 
    and saves the result to a CSV file.
    
    Args:
        predictions (np.ndarray): Predicted lithology class codes.
        df (pd.DataFrame): The original input DataFrame.
        output_path (str): Path to save the output CSV.
        pred_code_col (str): Column name for predicted numerical codes.
        pred_label_col (str): Column name for predicted string labels.
    """
    df_out = df.copy()
    
    # Append numerical prediction code
    df_out[pred_code_col] = predictions
    
    # Map numerical prediction code to string label
    mapping = get_lithology_mapping()
    df_out[pred_label_col] = df_out[pred_code_col].map(mapping)
    
    # Ensure directory exists
    dir_name = os.path.dirname(output_path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
        
    df_out.to_csv(output_path, index=False)
    print(f"Predictions successfully saved to: {output_path}")

if __name__ == "__main__":
    # Example usage:
    from train import train_random_forest, save_model
    
    # Create sample model
    X_train = pd.DataFrame(np.random.randn(50, 3), columns=['GR', 'RHOB', 'NPHI'])
    y_train = pd.Series(np.random.choice([0, 1, 2, 3], size=50))
    model = train_random_forest(X_train, y_train)
    
    model_path = "models/temp_rf.joblib"
    save_model(model, model_path)
    
    # Load and predict
    loaded_model = load_model(model_path)
    X_test = pd.DataFrame(np.random.randn(10, 3), columns=['GR', 'RHOB', 'NPHI'])
    preds = predict_lithology(loaded_model, X_test)
    print(f"Predictions: {preds}")
    
    # Save predictions
    out_path = "data/processed/temp_predictions.csv"
    save_predictions(preds, X_test, out_path)
    
    # Cleanup
    if os.path.exists(model_path):
        os.remove(model_path)
    if os.path.exists(out_path):
        os.remove(out_path)
        print("Cleaned up temp prediction files.")
