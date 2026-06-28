"""
Professional KPI Cards
Inspired by SLB / Halliburton Dashboard Design
"""

import streamlit as st


def metric_card(
    title: str,
    value,
    icon: str = "",
    subtitle: str = "",
    color: str = "#18C29C"
):
    """
    Professional dashboard metric card.
    """

    st.markdown(
        f"""
        <style>

        .metric-card{{
            background:#0E2233;
            border-radius:18px;
            padding:22px;
            border:1px solid #183A50;
            transition:0.25s;
            box-shadow:0px 8px 18px rgba(0,0,0,.35);
            height:185px;
        }}

        .metric-card:hover{{
            transform:translateY(-6px);
            border:1px solid {color};
            box-shadow:0px 10px 28px rgba(0,0,0,.55);
        }}

        .metric-icon{{
            font-size:34px;
            margin-bottom:12px;
        }}

        .metric-title{{
            color:#9CB4C8;
            font-size:15px;
            font-weight:500;
        }}

        .metric-value{{
            color:white;
            font-size:38px;
            font-weight:700;
            margin-top:10px;
        }}

        .metric-sub{{
            color:{color};
            margin-top:8px;
            font-size:14px;
        }}

        </style>

        <div class="metric-card">

            <div class="metric-icon">{icon}</div>

            <div class="metric-title">
                {title}
            </div>

            <div class="metric-value">
                {value}
            </div>

            <div class="metric-sub">
                {subtitle}
            </div>

        </div>

        """,
        unsafe_allow_html=True
    )


def dashboard_metrics():

    c1, c2, c3 = st.columns(3)

    with c1:

        metric_card(
            "Accuracy",
            "84.7%",
            "🎯",
            "Validation Accuracy",
            "#22D3EE"
        )

    with c2:

        metric_card(
            "Macro F1",
            "0.327",
            "📈",
            "Best Validation Score",
            "#A855F7"
        )

    with c3:

        metric_card(
            "Best Model",
            "Random Forest",
            "🌲",
            "Selected Automatically",
            "#22C55E"
        )

    c4, c5, c6 = st.columns(3)

    with c4:

        metric_card(
            "Samples",
            "117,511",
            "🛢",
            "FORCE Dataset",
            "#F97316"
        )

    with c5:

        metric_card(
            "Wells",
            "98",
            "🌍",
            "Training Wells",
            "#3B82F6"
        )

    with c6:

        metric_card(
            "Features",
            "46",
            "🧠",
            "Engineered Features",
            "#EAB308"
        )