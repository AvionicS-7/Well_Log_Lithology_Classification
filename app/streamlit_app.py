import os
import joblib
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from components.styles import load_css

from src.preprocessing import (
    replace_invalid_values,
    clean_missing_values,
)

from src.feature_engineering import engineer_features_pipeline

from src.predict import predict_lithology

from src.visualization import (
    well_log_tracks,
    feature_importance_plot,
)

from src.utils import get_lithology_mapping


# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------

st.set_page_config(
    page_title="Well Log Lithology Classification",
    page_icon="🪨",
    layout="wide"
)

load_css()



# -------------------------------------------------
# SIDEBAR
# -------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Home",
        "Dataset Overview",
        "Prediction",
        "Well Log Viewer",
        "Feature Importance",
        "About"
    ]
)


# -------------------------------------------------
# MODEL
# -------------------------------------------------

MODEL_PATH = "models/best_lithology_model.joblib"

if not os.path.exists(MODEL_PATH):

    st.error(
        "No trained model found.\n\nRun main.py first."
    )

    st.stop()

model = joblib.load(MODEL_PATH)


# -------------------------------------------------
# FEATURE LIST
# -------------------------------------------------

FEATURE_COLS = [

"GR",
"RHOB",
"NPHI",
"DTC",
"RDEP",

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

"GR_RHOB_PRODUCT",
"GR_NPHI_PRODUCT",

"PEF_RHOB_PRODUCT",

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
"RDEP_roll_std_11",

"DTC_roll_mean_5",
"DTC_roll_std_5",
"DTC_roll_mean_11",
"DTC_roll_std_11"

]


# -------------------------------------------------
# HOME PAGE
# -------------------------------------------------


# -------------------------------------------------
# HOME PAGE
# -------------------------------------------------

if page == "Home":

    st.title("🛢 Well Log Lithology Classification")

    st.caption(
        "FORCE 2020 • Petroleum Analytics Dashboard"
    )

    st.markdown("---")

    c1,c2,c3,c4 = st.columns(4)

    with c1:
        st.metric(
            "Accuracy",
            "84.7%",
            "Random Forest"
        )

    with c2:
        st.metric(
            "Macro F1",
            "0.327",
            "Validation"
        )

    with c3:
        st.metric(
            "Training Wells",
            "98"
        )

    with c4:
        st.metric(
            "Samples",
            "117,511"
        )

    st.markdown("---")

    left,right = st.columns([2,1])

    with left:

        st.subheader("Project Overview")

        st.write("""
    This application predicts lithology from well logs using Machine Learning.

    The workflow includes:

    - Data Cleaning
    - Feature Engineering
    - Random Forest
    - Logistic Regression
    - XGBoost
    - Lithology Prediction
    - Visualization
    """)

    with right:

        st.success("""
    ### Current Best Model

    🌲 Random Forest

    Accuracy : 84.7 %

    Macro F1 : 0.327
    """)

    st.markdown("---")

    c1,c2 = st.columns(2)

    with c1:

        st.info("""
### Dataset

FORCE 2020

117,511 Samples

98 Wells

46 Features
""")

    with c2:

        st.info("""
### Technology

Python

Scikit-Learn

XGBoost

Streamlit

Plotly
""")



# -------------------------------------------------
# DATASET PAGE
# -------------------------------------------------

elif page == "Dataset Overview":

    st.header("Dataset Explorer")

    uploaded = st.file_uploader(
        "Upload FORCE CSV",
        type=["csv"]
    )

    if uploaded:

        df = pd.read_csv(
            uploaded,
            sep=";"
        )

        st.success("Dataset Loaded")

        st.write(df.head())

        st.markdown("---")

        c1,c2,c3 = st.columns(3)

        c1.metric(
            "Rows",
            len(df)
        )

        c2.metric(
            "Columns",
            len(df.columns)
        )

        c3.metric(
            "Wells",
            df["WELL"].nunique()
        )

        st.markdown("---")

        st.subheader("Missing Values")

        st.dataframe(
            df.isna().sum().sort_values(
                ascending=False
            )
        )

# -------------------------------------------------
# PREDICTION PAGE
# -------------------------------------------------

elif page == "Prediction":

    st.header("Lithology Prediction")

    uploaded = st.file_uploader(
        "Upload Well Log CSV",
        type=["csv"]
    )

    if uploaded:

        df = pd.read_csv(uploaded, sep=";")

        st.success("Dataset Uploaded Successfully")

        # -----------------------------
        # Cleaning
        # -----------------------------

        with st.spinner("Cleaning Data..."):

            df = replace_invalid_values(df)

            df = clean_missing_values(
                df,
                strategy="interpolate"
            )

        # -----------------------------
        # Feature Engineering
        # -----------------------------

        with st.spinner("Engineering Features..."):

            df = engineer_features_pipeline(df)

        # -----------------------------
        # Feature Check
        # -----------------------------

        missing = [
            f for f in FEATURE_COLS
            if f not in df.columns
        ]

        if len(missing) > 0:

            st.error("Missing Features")

            st.write(missing)

            st.stop()

        X = df[FEATURE_COLS]

        # -----------------------------
        # Prediction
        # -----------------------------

        with st.spinner("Predicting Lithology..."):

            preds = predict_lithology(
                model,
                X
            )

        mapping = get_lithology_mapping()

        df["Predicted_Code"] = preds

        df["Predicted_Lithology"] = (
            df["Predicted_Code"]
            .map(mapping)
        )

        st.success("Prediction Completed")

        st.dataframe(
            df[
                [
                    "WELL",
                    "DEPTH_MD",
                    "Predicted_Lithology"
                ]
            ]
        )

        st.download_button(

            "Download Predictions",

            df.to_csv(index=False),

            file_name="predictions.csv",

            mime="text/csv"

        )



# -------------------------------------------------
# WELL LOG VIEWER
# -------------------------------------------------

elif page == "Well Log Viewer":

    st.header("Well Log Viewer")

    uploaded = st.file_uploader(
        "Upload Predicted CSV",
        type=["csv"]
    )

    if uploaded:

        df = pd.read_csv(uploaded)

        if "WELL" in df.columns:

            wells = sorted(
                df["WELL"].unique()
            )

            selected = st.selectbox(
                "Select Well",
                wells
            )

            df = df[
                df["WELL"] == selected
            ]

        fig = well_log_tracks(

            df,

            depth_col="DEPTH_MD",

            logs=[
                "GR",
                "RDEP",
                "RHOB",
                "NPHI",
                "DTC"
            ],

            pred_lithology_col="Predicted_Lithology"

        )

        st.pyplot(fig)



# -------------------------------------------------
# FEATURE IMPORTANCE
# -------------------------------------------------

elif page == "Feature Importance":

    st.header("Random Forest Feature Importance")

    if hasattr(model, "feature_importances_"):

        fig = feature_importance_plot(

            model,

            FEATURE_COLS

        )

        st.pyplot(fig)

        importance = pd.DataFrame({

            "Feature": FEATURE_COLS,

            "Importance": model.feature_importances_

        })

        importance = importance.sort_values(

            "Importance",

            ascending=False

        )

        st.dataframe(importance)

    else:

        st.info(

            "Feature importance available only for Random Forest."

        )
# -------------------------------------------------
# ABOUT PAGE
# -------------------------------------------------

elif page == "About":

    st.header("About This Project")

    st.markdown("""
## Well Log Lithology Classification

This project predicts subsurface lithology using Machine Learning on
the **FORCE 2020 Well Log Dataset**.

### Machine Learning Pipeline

- Data Cleaning
- Missing Value Imputation
- Feature Engineering
- Random Forest
- Logistic Regression
- XGBoost
- Model Evaluation
- Lithology Prediction

---

### Input Logs

- GR
- RHOB
- NPHI
- DTC
- RDEP

---

### Engineered Features

- Density-Neutron Separation
- Resistivity Ratios
- Log Transforms
- Gradient Features
- Rolling Statistics
- Interaction Features

---

### Dataset

FORCE 2020 Well Log Competition Dataset

---

### Developed Using

- Python
- Pandas
- NumPy
- Scikit-Learn
- XGBoost
- Matplotlib
- Streamlit

""")

    st.markdown("---")

    st.success(
        "Project completed successfully."
    )



# -------------------------------------------------
# FOOTER
# -------------------------------------------------

st.markdown("---")

c1, c2, c3 = st.columns(3)

with c1:

    st.metric(
        "Models",
        "3"
    )

with c2:

    st.metric(
        "Engineered Features",
        len(FEATURE_COLS)
    )

with c3:

    st.metric(
        "Dataset",
        "FORCE 2020"
    )

st.markdown("---")

st.caption(
    "Well Log Lithology Classification | IIT Kharagpur Portfolio Project"
)