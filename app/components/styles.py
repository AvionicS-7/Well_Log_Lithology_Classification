import streamlit as st


def load_css():
    st.markdown("""
<style>

/* ===========================
BACKGROUND
=========================== */

.stApp{
    background-color:#081521;
    color:white;
}


/* ===========================
SIDEBAR
=========================== */

section[data-testid="stSidebar"]{
    background:#06111C;
    border-right:1px solid #163247;
}


/* ===========================
TITLE
=========================== */

.main-title{
    font-size:42px;
    font-weight:700;
    color:white;
}

.sub-title{
    font-size:18px;
    color:#9BB2C9;
}


/* ===========================
METRIC CARDS
=========================== */

.metric-card{

background:#0F2335;

padding:20px;

border-radius:16px;

border:1px solid #1F3A4C;

box-shadow:0px 5px 15px rgba(0,0,0,.4);

transition:.3s;

margin-bottom:10px;

}

.metric-card:hover{

transform:translateY(-5px);

border:1px solid #2ED6C4;

}


/* ===========================
SECTION TITLE
=========================== */

.section-title{

font-size:30px;

font-weight:700;

margin-top:15px;

margin-bottom:20px;

color:white;

}


/* ===========================
BUTTON
=========================== */

.stButton>button{

background:#00A3A3;

color:white;

border-radius:10px;

height:45px;

font-weight:bold;

border:none;

}

.stButton>button:hover{

background:#13C6C6;

}


/* ===========================
DATAFRAME
=========================== */

[data-testid="stDataFrame"]{

border-radius:15px;

}


/* ===========================
EXPANDER
=========================== */

.streamlit-expanderHeader{

font-size:18px;

}


/* ===========================
FOOTER
=========================== */

footer{

visibility:hidden;

}


/* ===========================
SCROLLBAR
=========================== */

::-webkit-scrollbar{

width:10px;

}

::-webkit-scrollbar-thumb{

background:#00A3A3;

border-radius:10px;

}


/* ===========================
PLOTLY
=========================== */

.js-plotly-plot{

border-radius:15px;

}


/* ===========================
TEXT
=========================== */

h1,h2,h3,h4,h5{

color:white;

}

p{

color:#B8C4D0;

}

</style>
""",
unsafe_allow_html=True)