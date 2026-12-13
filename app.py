
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Population Growth Predictor",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# PREMIUM HTML + CSS DESIGN
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #080C1C, #11152E, #1D1640);
    color: #FFFFFF;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #11152E, #241747);
    border-right: 1px solid #41336B;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    text-align: center;
    background: linear-gradient(90deg, #38BDF8, #A78BFA, #F472B6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    color: #B9B9D3;
    font-size: 14px;
    margin-bottom: 30px;
}

.metric-card {
    background: linear-gradient(135deg, #20274C, #34245B);
    border: 1px solid #51427B;
    border-radius: 16px;
    padding: 22px;
    text-align: center;
    min-height: 120px;
    box-shadow: 0 5px 20px rgba(0,0,0,0.25);
}

.metric-card h4 {
    color: #B9B8D8;
    font-size: 14px;
    margin: 0;
}

.metric-card h2 {
    color: #FFFFFF;
    font-size: 27px;
    font-weight: 700;
    margin: 10px 0 0 0;
}

.section-title {
    color: #C4B5FD;
    font-size: 22px;
    font-weight: 700;
    border-left: 4px solid #A78BFA;
    padding-left: 12px;
    margin-top: 25px;
    margin-bottom: 15px;
}

.info-box {
    background: linear-gradient(120deg, #172554, #312E81);
    border: 1px solid #6366F1;
    border-radius: 14px;
    padding: 18px;
    color: #E0E7FF;
    margin-top: 15px;
}

.stButton > button {
    background: linear-gradient(90deg, #7C3AED, #DB2777);
    color: white;
    border: none;
    border-radius: 10px;
    height: 48px;
    font-weight: 700;
    width: 100%;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #9333EA, #EC4899);
    color: white;
    border: none;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #51427B;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# HEADER
# =====================================================

st.markdown("""
<div class="main-title">
    🌍 POPULATION GROWTH PREDICTOR
</div>

<div class="subtitle">
    Artificial Intelligence & Machine Learning |
    Future Population Growth Analysis
</div>
""", unsafe_allow_html=True)


# =====================================================
# LOAD DATASET
# =====================================================

@st.cache_data
def load_data():

    df = pd.read_csv("popolation_growth.csv")

    year_columns = [
        col for col in df.columns
        if str(col).isdigit()
    ]

    df = df.dropna(subset=["Country Name"])

    data = df.melt(
        id_vars=["Country Name", "Country Code"],
        value_vars=year_columns,
        var_name="Year",
        value_name="Growth_Rate"
    )

    data["Year"] = pd.to_numeric(
        data["Year"], errors="coerce"
    )

    data["Growth_Rate"] = pd.to_numeric(
        data["Growth_Rate"], errors="coerce"
    )

    data = data.dropna(
        subset=["Year", "Growth_Rate"]
    )

    data["Year"] = data["Year"].astype(int)

    data = data.sort_values(
        ["Country Name", "Year"]
    ).reset_index(drop=True)

    return data


try:
    data = load_data()

except FileNotFoundError:
    st.error(
        "Dataset not found! Keep popolation_growth.csv "
        "inside the same folder as app.py."
    )
    st.stop()


# =====================================================
# FEATURE ENGINEERING
# =====================================================

@st.cache_resource
def train_model(data):

    df = data.copy()

    df["Previous_1"] = df.groupby(
        "Country Name"
    )["Growth_Rate"].shift(1)

    df["Previous_2"] = df.groupby(
        "Country Name"
    )["Growth_Rate"].shift(2)

    df["Previous_3"] = df.groupby(
        "Country Name"
    )["Growth_Rate"].shift(3)

    df["Moving_Average"] = df[
        ["Previous_1", "Previous_2", "Previous_3"]
    ].mean(axis=1)

    df = df.dropna().copy()

    features = [
        "Year",
        "Previous_1",
        "Previous_2",
        "Previous_3",
        "Moving_Average"
    ]

    X = df[features]
    y = df["Growth_Rate"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_split=4,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test, predictions
    )

    r2 = r2_score(
        y_test, predictions
    )

    return model, mae, r2


with st.spinner("Training Machine Learning Model..."):

    model, mae, r2 = train_model(data)


# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.markdown(
    "# 🌐 CONTROL PANEL"
)

st.sidebar.markdown(
    "### Select Your Country"
)

countries = sorted(
    data["Country Name"].unique()
)

default_index = (
    countries.index("India")
    if "India" in countries
    else 0
)

selected_country = st.sidebar.selectbox(
    "Choose Country",
    countries,
    index=default_index
)

st.sidebar.markdown("---")

st.sidebar.markdown("### Prediction Settings")

forecast_years = st.sidebar.slider(
    "Future Prediction Years",
    min_value=1,
    max_value=5,
    value=5
)

st.sidebar.markdown("---")

st.sidebar.info(
    "Algorithm: Random Forest Regression"
)

st.sidebar.success(
    "Dataset Loaded Successfully"
)


# =====================================================
# DASHBOARD METRICS
# =====================================================

st.markdown(
    '<div class="section-title">📊 PROJECT OVERVIEW</div>',
    unsafe_allow_html=True
)

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown(f"""
    <div class="metric-card">
        <h4>🌍 Countries / Regions</h4>
        <h2>{data['Country Name'].nunique()}</h2>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="metric-card">
        <h4>📅 Historical Period</h4>
        <h2>1960–2024</h2>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class="metric-card">
        <h4>🤖 Mean Absolute Error</h4>
        <h2>{mae:.3f}</h2>
    </div>
    """, unsafe_allow_html=True)

with c4:
    st.markdown(f"""
    <div class="metric-card">
        <h4>📈 R² Score</h4>
        <h2>{r2:.3f}</h2>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# COUNTRY DATA
# =====================================================

country_data = data[
    data["Country Name"] == selected_country
].sort_values("Year").copy()

last_year = int(country_data["Year"].max())

last_values = country_data[
    "Growth_Rate"
].tail(3).tolist()

if len(last_values) < 3:
    st.error("Not enough historical data for prediction.")
    st.stop()


# =====================================================
# PREDICTION BUTTON
# =====================================================

st.markdown(
    '<div class="section-title">🔮 FUTURE GROWTH PREDICTION</div>',
    unsafe_allow_html=True
)

st.markdown(f"""
<div class="info-box">
    <b>Selected Country:</b> {selected_country}<br>
    <b>Last Historical Year:</b> {last_year}<br>
    <b>Prediction Period:</b>
    {last_year + 1} - {last_year + forecast_years}
</div>
""", unsafe_allow_html=True)


if st.button("🚀 GENERATE POPULATION GROWTH PREDICTION"):

    values = last_values.copy()

    future_results = []

    for year in range(
        last_year + 1,
        last_year + forecast_years + 1
    ):

        prev1 = values[-1]
        prev2 = values[-2]
        prev3 = values[-3]

        moving_avg = np.mean(
            [prev1, prev2, prev3]
        )

        input_df = pd.DataFrame([{
            "Year": year,
            "Previous_1": prev1,
            "Previous_2": prev2,
            "Previous_3": prev3,
            "Moving_Average": moving_avg
        }])

        prediction = model.predict(input_df)[0]

        future_results.append({
            "Country": selected_country,
            "Year": year,
            "Predicted Growth Rate (%)": round(
                prediction, 3
            )
        })

        values.append(prediction)

    result = pd.DataFrame(future_results)

    st.session_state["prediction_result"] = result


# =====================================================
# DISPLAY PREDICTIONS
# =====================================================

if "prediction_result" in st.session_state:

    result = st.session_state["prediction_result"]

    if result["Country"].iloc[0] != selected_country:
        del st.session_state["prediction_result"]
        st.rerun()

    st.markdown(
        '<div class="section-title">📋 PREDICTION RESULTS</div>',
        unsafe_allow_html=True
    )

    st.dataframe(
        result,
        use_container_width=True,
        hide_index=True
    )

    # Download button

    csv = result.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇️ DOWNLOAD PREDICTION REPORT",
        data=csv,
        file_name="population_growth_predictions.csv",
        mime="text/csv"
    )

    # =================================================
    # FUTURE PREDICTION GRAPH
    # =================================================

    st.markdown(
        '<div class="section-title">📈 FUTURE GROWTH ANALYSIS</div>',
        unsafe_allow_html=True
    )

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=country_data["Year"],
        y=country_data["Growth_Rate"],
        mode="lines",
        name="Historical Growth",
        line=dict(color="#38BDF8", width=3)
    ))

    fig.add_trace(go.Scatter(
        x=result["Year"],
        y=result["Predicted Growth Rate (%)"],
        mode="lines+markers",
        name="Future Prediction",
        line=dict(color="#F472B6", width=4),
        marker=dict(size=10)
    ))

    fig.update_layout(
        title=f"Population Growth Forecast - {selected_country}",
        xaxis_title="Year",
        yaxis_title="Annual Growth Rate (%)",
        template="plotly_dark",
        paper_bgcolor="#11152E",
        plot_bgcolor="#171B38",
        font=dict(color="white"),
        legend=dict(
            orientation="h",
            y=1.12
        ),
        height=480
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# =====================================================
# HISTORICAL ANALYSIS
# =====================================================

st.markdown(
    '<div class="section-title">📊 HISTORICAL POPULATION ANALYSIS</div>',
    unsafe_allow_html=True
)

history_fig = go.Figure()

history_fig.add_trace(go.Scatter(
    x=country_data["Year"],
    y=country_data["Growth_Rate"],
    mode="lines",
    name="Historical Growth Rate",
    line=dict(color="#A78BFA", width=3),
    fill="tozeroy",
    fillcolor="rgba(167,139,250,0.12)"
))

history_fig.update_layout(
    title=f"Historical Growth Rate - {selected_country}",
    xaxis_title="Year",
    yaxis_title="Growth Rate (%)",
    template="plotly_dark",
    paper_bgcolor="#11152E",
    plot_bgcolor="#171B38",
    font=dict(color="white"),
    height=400
)

st.plotly_chart(
    history_fig,
    use_container_width=True
)


# =====================================================
# MODEL INFORMATION
# =====================================================

st.markdown(
    '<div class="section-title">🤖 MODEL INFORMATION</div>',
    unsafe_allow_html=True
)

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    <div class="metric-card">
        <h4>Machine Learning Algorithm</h4>
        <h2>Random Forest</h2>
        <p style="color:#C4B5FD">
            Regression Model
        </p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="metric-card">
        <h4>Mean Absolute Error</h4>
        <h2>{mae:.4f}</h2>
        <p style="color:#C4B5FD">
            Lower values indicate smaller errors
        </p>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# FOOTER
# =====================================================

st.markdown("""
<br><br>
<div style="
    text-align:center;
    padding:20px;
    background:linear-gradient(90deg,#20274C,#34245B);
    border-radius:15px;
    border:1px solid #51427B;
">
    <h3 style="color:#C4B5FD;">
        🌍 POPULATION GROWTH PREDICTOR
    </h3>
    <p style="color:#B9B9D3;">
        Developed using Python | Streamlit | Machine Learning
    </p>
    <p style="color:#A78BFA;">
        Artificial Intelligence & Machine Learning Project
    </p>
</div>
""", unsafe_allow_html=True)
