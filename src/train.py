"""
Model Training Module.
Contains functions for training Logistic Regression, Random Forest, and XGBoost models.
Also handles saving trained models/pipelines to disk.
"""

import os
from typing import Any, Dict
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
import xgboost as xgb

def train_logistic_regression(X_train: pd.DataFrame, 
                              y_train: pd.Series, 
                              hyperparameters: Dict[str, Any] = None) -> Pipeline:
    """
    Trains a Logistic Regression model wrapped in a scikit-learn Pipeline 
    that automatically standardizes/scales the input features.
    
    Args:
        X_train (pd.DataFrame): Training features.
        y_train (pd.Series): Training labels.
        hyperparameters (Dict[str, Any]): Dict of hyperparameters for LogisticRegression.
        
    Returns:
        Pipeline: Trained scikit-learn Pipeline (StandardScaler + LogisticRegression).
    """
    if hyperparameters is None:
        hyperparameters = {
            'max_iter': 1000,
            'random_state': 42,
            'solver': 'lbfgs'
        }
        
    # Logistic Regression is sensitive to feature scales, so standardizing is a must.
    # Wrapping it in a Pipeline ensures that scaling parameters are saved and applied 
    # to inference data without leakage.
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(**hyperparameters))
    ])
    
    pipeline.fit(X_train, y_train)
    return pipeline

def train_random_forest(X_train: pd.DataFrame, 
                        y_train: pd.Series, 
                        hyperparameters: Dict[str, Any] = None) -> RandomForestClassifier:
    """
    Trains a Random Forest Classifier. Tree-based model, so no scaling is required.
    
    Args:
        X_train (pd.DataFrame): Training features.
        y_train (pd.Series): Training labels.
        hyperparameters (Dict[str, Any]): Dict of hyperparameters for RandomForestClassifier.
        
    Returns:
        RandomForestClassifier: Trained Random Forest model.
    """
    if hyperparameters is None:
        hyperparameters = {
        "n_estimators": 150,
        "max_depth": 15,
        "min_samples_split": 10,
        "min_samples_leaf": 4,
        "max_features": "sqrt",
        "class_weight": "balanced",
        "random_state": 42,
        "n_jobs": 4
    }
        
    rf_model = RandomForestClassifier(**hyperparameters)
    rf_model.fit(X_train, y_train)
    return rf_model

def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    hyperparameters: Dict[str, Any] = None
    ):
    """
    Train an XGBoost classifier using LabelEncoder because
    XGBoost requires labels to be consecutive integers.
    """

    if hyperparameters is None:
        hyperparameters = {
            "n_estimators": 100,
            "max_depth": 6,
            "learning_rate": 0.1,
            "random_state": 42,
            "eval_metric": "mlogloss",
            "n_jobs": -1
        }

    # Encode lithology labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y_train)

    model = xgb.XGBClassifier(**hyperparameters)

    model.fit(X_train, y_encoded)

    # Store encoder inside the model
    model.label_encoder_custom = label_encoder

    return model
def save_model(model: Any, path: str) -> None:
    """
    Saves a trained model or pipeline to a file using joblib.
    
    Args:
        model (Any): The model/pipeline to save.
        path (str): Filepath to save the model to.
    """
    # Ensure directory exists
    dir_name = os.path.dirname(path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
        
    joblib.dump(model, path)
    print(f"Model successfully saved to: {path}")

if __name__ == "__main__":
    # Example usage:
    import numpy as np
    
    # Generate dummy training data
    np.random.seed(42)
    X = pd.DataFrame(np.random.randn(100, 4), columns=['F1', 'F2', 'F3', 'F4'])
    y = pd.Series(np.random.choice([0, 1, 2], size=100))
    
    print("Training Logistic Regression Pipeline...")
    lr_pipe = train_logistic_regression(X, y)
    print(f"LR Model classes: {lr_pipe.classes_}")
    
    print("\nTraining Random Forest...")
    rf = train_random_forest(X, y)
    print(f"RF Feature Importances: {rf.feature_importances_}")
    
    print("\nTraining XGBoost...")
    xgb_c = train_xgboost(X, y)
    print(f"XGB Classes: {xgb_c.classes_}")
    
    # Test saving
    test_path = "models/test_model.joblib"
    save_model(rf, test_path)
    if os.path.exists(test_path):
        os.remove(test_path)
        print("Cleaned up saved model.")
