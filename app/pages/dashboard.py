import streamlit as st


def show_dashboard():

    # ----------------------------------------------------
    # HEADER
    # ----------------------------------------------------

    st.title("🛢 Well Log Lithology Classification")

    st.caption(
        "FORCE 2020 Petroleum Analytics Platform"
    )

    st.divider()

    # ----------------------------------------------------
    # KPI SECTION
    # ----------------------------------------------------

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric(
            label="Accuracy",
            value="84.7 %",
            delta="+2.1%"
        )

    with c2:
        st.metric(
            label="Macro F1",
            value="0.327",
            delta="+0.04"
        )

    with c3:
        st.metric(
            label="Training Wells",
            value="98"
        )

    with c4:
        st.metric(
            label="Samples",
            value="117,511"
        )

    st.divider()

    # ----------------------------------------------------
    # INFORMATION
    # ----------------------------------------------------

    left, right = st.columns([2, 1])

    with left:

        st.subheader("Project Overview")

        st.write("""
This application predicts subsurface lithology using Machine Learning models
trained on the FORCE 2020 Well Log Dataset.

### Pipeline

- Data Cleaning
- Missing Value Handling
- Feature Engineering
- Random Forest
- Logistic Regression
- XGBoost
- Lithology Prediction
- Visualization
""")

    with right:

        st.success("""
### Best Model

🌲 Random Forest

Accuracy : **84.7%**

Macro F1 : **0.327**

46 Engineered Features
""")

    st.divider()

    # ----------------------------------------------------
    # PROJECT SUMMARY
    # ----------------------------------------------------

    c1, c2 = st.columns(2)

    with c1:

        st.info("""
### Dataset

• FORCE 2020

• 117,511 Samples

• 98 Wells

• 46 Features
""")

    with c2:

        st.info("""
### Technologies

• Python

• Streamlit

• Scikit-Learn

• XGBoost

• Plotly
""")

    st.divider()

    # ----------------------------------------------------
    # FOOTER
    # ----------------------------------------------------

    st.caption(
        "IIT Kharagpur | Well Log Lithology Classification | FORCE 2020"
    )