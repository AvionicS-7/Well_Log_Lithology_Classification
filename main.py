"""
Main Pipeline Orchestrator.
Runs the end-to-end Machine Learning pipeline:
1. Setup folders and generate synthetic well log data (if raw is missing).
2. Load and preprocess/clean the well logs.
3. Engineer petrophysical and statistical features.
4. Split data by well to avoid autocorrelation leakage.
5. Train Logistic Regression, Random Forest, and XGBoost classifiers.
6. Evaluate models and select the best one based on Macro F1-Score.
7. Save the best model and export prediction results.
"""

import os
import pandas as pd
import numpy as np

from src.eda import generate_eda

from src.utils import setup_directories, get_lithology_mapping, FORCE_RAW_PATH
from src.data_loader import load_csv
from src.preprocessing import replace_invalid_values, clean_missing_values, train_test_split_by_well
from src.feature_engineering import engineer_features_pipeline
from src.train import train_logistic_regression, train_random_forest, train_xgboost, save_model
from src.evaluate import evaluate_classifier
from src.predict import predict_lithology, save_predictions
from src.visualization import (
    correlation_heatmap,
    feature_importance_plot,
    confusion_matrix_plot,
    well_log_tracks,
)

def main():
    print("=" * 60)
    print("      STARTING WELL LOG LITHOLOGY CLASSIFICATION PIPELINE      ")
    print("=" * 60)
    
    # Step 1: Directory Setup
    # Step 2: Load FORCE dataset
    print("[2/7] Loading FORCE 2020 dataset...")

    raw_data_path = FORCE_RAW_PATH

    df_raw = load_csv(raw_data_path, sep=";")

    print(f"Dataset shape: {df_raw.shape}")
    print(f"Number of wells: {df_raw['WELL'].nunique()}")

    generate_eda(df_raw)
    
    
    # Step 3: Preprocessing & Cleaning
    print("\n[2/7] Preprocessing and cleaning well logs...")
    df_cleaned = replace_invalid_values(df_raw)
    df_cleaned = clean_missing_values(df_cleaned, strategy='interpolate')
    print(f"Missing values after cleaning: {df_cleaned.isna().sum().sum()}")
    
    # Step 4: Feature Engineering
    print("\n[3/7] Engineering petrophysical and statistical features...")
    df_featured = engineer_features_pipeline(df_cleaned)
    print("\nColumns after feature engineering:")
    for col in df_featured.columns:
        print(col)
    print("\nColumns after feature engineering:\n")
    print(df_featured.columns.tolist())
    print(f"Featured dataset dimensions: {df_featured.shape}")
    
    # Step 5: Train / Validation Splitting (By Well)
    print("\n[4/7] Splitting data by well...")
    # Use one real FORCE well for validation
    val_well = df_featured["WELL"].unique()[0]

    train_df, val_df = train_test_split_by_well(
        df_featured,
        well_col="WELL",
        test_wells=[val_well]
    )
    print(f"Validation well: {val_well}")
    train_df = train_df.sample(
    frac=0.35,
    random_state=42
    )

    print(f"Training samples after sampling: {len(train_df)}")
    # Define features
    feature_cols = [

    "GR",
    "SGR",
    "RHOB",
    "NPHI",
    "DTC",
    "DTS",

    "RDEP",
    "RMED",
    "RSHA",

    "PEF",
    "SP",
    "DRHO",
    "CALI",
    "DCAL",
    "ROP",

    "NPHI_RHOB_SEP",
    "NPHI_RHOB_DIFF",

    "GR_RDEP_RATIO",
    "RDEP_RMED_RATIO",
    "RDEP_RSHA_RATIO",
    "RMED_RSHA_RATIO",

    "LOG_RDEP",
    "LOG_RMED",
    "LOG_RSHA",

    "RHOB_NPHI_PRODUCT",
    "RHOB_NPHI_RATIO",

    "PEF_RHOB_PRODUCT",
    "GR_RHOB_PRODUCT",
    
    "GR_NPHI_PRODUCT",
    "DTC_RHOB_RATIO",
    "SP_GR_RATIO",

    "grad_GR",
    "grad_RHOB",
    "grad_NPHI",
    "grad_DTC",
    "grad_RDEP",

    "GR_roll_mean_5",
    "GR_roll_std_5",
    "GR_roll_mean_11",
    "GR_roll_std_11",

    "RHOB_roll_mean_5",
    "RHOB_roll_std_5",
    "RHOB_roll_mean_11",
    "RHOB_roll_std_11",

    "NPHI_roll_mean_5",
    "NPHI_roll_std_5",
    "NPHI_roll_mean_11",
    "NPHI_roll_std_11",

    "RDEP_roll_mean_5",
    "RDEP_roll_std_5",
    "RDEP_roll_mean_11",
    "RDEP_roll_std_11"
    ]
    
    X_train = train_df[feature_cols]
    y_train = train_df["FORCE_2020_LITHOFACIES_LITHOLOGY"]
    y_val = val_df["FORCE_2020_LITHOFACIES_LITHOLOGY"]
    X_val = val_df[feature_cols]
   
    
    # Step 6: Model Training & Evaluation
    print("\n[5/7] Training classification models...")
    
    print("\n---> Training Logistic Regression Pipeline...")
    model_lr = train_logistic_regression(X_train, y_train)
    preds_lr = model_lr.predict(X_val)
    
    print("\n---> Training Random Forest Classifier...")
    model_rf = train_random_forest(X_train, y_train)
    preds_rf = model_rf.predict(X_val)
    
    print("\n---> Training XGBoost Classifier...")
    model_xgb = train_xgboost(X_train, y_train)
    preds_xgb = model_xgb.label_encoder_custom.inverse_transform(
    model_xgb.predict(X_val).astype(int)
    )
    
    # Evaluate
    lith_names = list(get_lithology_mapping().values())
    
    print("\n=== LOGISTIC REGRESSION EVALUATION ===")
    eval_lr = evaluate_classifier(y_val, preds_lr, labels=lith_names)
    
    print("\n=== RANDOM FOREST EVALUATION ===")
    eval_rf = evaluate_classifier(y_val, preds_rf, labels=lith_names)
    
    print("\n=== XGBOOST EVALUATION ===")
    eval_xgb = evaluate_classifier(y_val, preds_xgb, labels=lith_names)
    
    print("\nGenerating visualizations...")
    correlation_heatmap(train_df, feature_cols)
    feature_importance_plot(model_rf, feature_cols)
    confusion_matrix_plot(eval_rf["confusion_matrix"], [str(i) for i in sorted(y_train.unique())])
    val_plot = val_df.copy()
    val_plot["Predicted"] = preds_rf
    try:
        well_log_tracks(val_plot, depth_col="DEPTH_MD", lithology_col="FORCE_2020_LITHOFACIES_LITHOLOGY", pred_lithology_col="Predicted")
    except Exception as e:
        print(f"Well log plot skipped: {e}")

    # Step 7: Model Selection & Saving
    print("\n[6/7] Selecting best performing model...")
    models_dict = {
        'Logistic Regression': (model_lr, eval_lr['f1_macro']),
        'Random Forest': (model_rf, eval_rf['f1_macro']),
        'XGBoost': (model_xgb, eval_xgb['f1_macro'])
    }
    
    # Pick the model with the highest Macro F1-Score
    best_name = max(models_dict, key=lambda k: models_dict[k][1])
    best_model, best_f1 = models_dict[best_name]
    print(f"Selected Model: {best_name} with Validation Macro F1-Score: {best_f1:.4f}")
    
    best_model_path = os.path.join("models", "best_lithology_model.joblib")
    save_model(best_model, best_model_path)
    
    # Extra models save for comparison in Streamlit / Notebooks
    save_model(model_rf, os.path.join("models", "random_forest_model.joblib"))
    save_model(model_xgb, os.path.join("models", "xgboost_model.joblib"))
    
    # Run test predictions using best model
    print("\n[7/7] Saving predictions on validation well...")
    val_preds = predict_lithology(best_model, X_val)
    
    predictions_output_path = os.path.join("data", "processed", f"validation_well_predictions.csv")
    save_predictions(val_preds, val_df, predictions_output_path)
    
    print("\n" + "=" * 60)
    print("          PIPELINE EXECUTION COMPLETED SUCCESSFULLY           ")
    print("=" * 60)

if __name__ == "__main__":
    main()
