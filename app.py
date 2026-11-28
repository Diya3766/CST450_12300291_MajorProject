import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="My Farm | CropWise AI",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# PROFESSIONAL GREEN THEME
# ==========================================
st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #F5F8F3;
}

[data-testid="stSidebar"] {
    background-color: #123D2B;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

[data-testid="stSidebar"] hr {
    border-color: #416B53;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 8px 10px;
    border-radius: 8px;
}

h1 {
    color: #173F2C;
    font-weight: 800;
}

h2, h3 {
    color: #24583A;
    font-weight: 700;
}

p {
    color: #52665A;
}

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E1EADF;
    border-radius: 14px;
    padding: 18px;
    box-shadow: 0 3px 12px rgba(20, 60, 35, 0.05);
}

[data-testid="stMetricLabel"] {
    color: #587060;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    color: #174D32;
    font-weight: 800;
}

.stButton > button {
    background-color: #237447;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 12px 20px;
    font-weight: 700;
    transition: 0.2s;
}

.stButton > button:hover {
    background-color: #155A35;
    color: white;
    border: none;
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    border-radius: 9px;
}

[data-testid="stPlotlyChart"] {
    background: white;
    border-radius: 14px;
    padding: 8px;
    border: 1px solid #E5EDE3;
}

.hero {
    background: linear-gradient(115deg, #174B32, #398052);
    padding: 30px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 32px;
    margin-bottom: 8px;
}

.hero p {
    color: #E4F2E7;
    font-size: 15px;
}

.section-label {
    color: #43815A;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 1.5px;
}

.result-card {
    background: linear-gradient(120deg, #E5F4E8, #FFFFFF);
    border: 1px solid #B9D9BE;
    padding: 24px;
    border-radius: 15px;
    margin-top: 15px;
}

.result-card h2 {
    color: #174D32;
    margin-bottom: 5px;
}

.result-number {
    color: #237447;
    font-size: 38px;
    font-weight: 800;
}

.about-card {
    background: white;
    padding: 20px;
    border: 1px solid #E2EADF;
    border-radius: 13px;
    margin-bottom: 12px;
}

.footer {
    text-align: center;
    color: #809286;
    font-size: 12px;
    padding: 25px 0 10px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD MODEL AND DATA
# ==========================================
@st.cache_resource
def load_model():
    return joblib.load("Crop_Yield_Random_Forest_Model.pkl")


@st.cache_data
def load_data():
    return pd.read_csv("Crop_Yield_Cleaned.csv")


model = load_model()
df = load_data()


# ==========================================
# COMMON FUNCTIONS
# ==========================================
def page_header(title, subtitle):
    st.markdown(
        f"""
        <div class="section-label">MY FARM / CROPWISE AI</div>
        <h1>{title}</h1>
        <p>{subtitle}</p>
        """,
        unsafe_allow_html=True
    )


def chart_layout(fig, height=420):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=20, r=20, t=55, b=35),
        font=dict(family="Inter", color="#42584A"),
        title_font=dict(size=17, color="#174D32"),
        paper_bgcolor="white",
        plot_bgcolor="white",
        legend_title_text=""
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#EAF0E8")
    return fig


def footer():
    st.markdown(
        """
        <div class="footer">
        🌾 MY FARM – CROPWISE AI | Smart Agriculture Analytics
        <br>Data-driven insights for informed agricultural decisions
        </div>
        """,
        unsafe_allow_html=True
    )


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================
with st.sidebar:

    st.markdown(
        """
        <div style="text-align:center; padding:18px 5px 12px;">
            <div style="font-size:45px;">🌾</div>
            <h2 style="color:white !important; margin:5px 0;">
                MY FARM
            </h2>
            <p style="color:#C5E1CC !important; font-size:13px;">
                C R O P W I S E  A I
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### MENU")

    page = st.radio(
        "Navigate",
        [
            "🏠 Farm Overview",
            "🤖 Yield Prediction",
            "📊 Crop Analytics",
            "ℹ️ About Project"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown(
        """
        <div style="background:#24543B; padding:15px; border-radius:12px;">
            <p style="color:#D8EADD !important; font-size:12px;">
                🌱 SMART FARMING
            </p>
            <p style="color:white !important; font-size:13px;">
                Turning agricultural data into meaningful insights.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )


# ==========================================
# 1. FARM OVERVIEW
# ==========================================
if page == "🏠 Farm Overview":

    st.markdown(
        """
        <div class="hero">
            <div style="font-size:14px; font-weight:600;">
                🌱 WELCOME TO SMART AGRICULTURE
            </div>
            <h1>My Farm – CropWise AI</h1>
            <p>
                Explore agricultural insights, analyze crop performance
                and generate machine-learning-based yield estimates.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("### 📈 Agricultural Data at a Glance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("🌱 Total Records", f"{len(df):,}")
    col2.metric("🌾 Total Crops", f"{df['Crop'].nunique():,}")
    col3.metric("📍 States Covered", f"{df['State'].nunique():,}")
    col4.metric(
        "🌧️ Average Rainfall",
        f"{df['Annual_Rainfall'].mean():,.0f}"
    )

    st.divider()

    st.markdown("### 🌾 Crop Yield Performance")

    crop_yield = (
        df.groupby("Crop", as_index=False)["Yield"]
        .mean()
        .sort_values("Yield", ascending=False)
        .head(15)
    )

    fig = px.bar(
        crop_yield.sort_values("Yield"),
        x="Yield",
        y="Crop",
        orientation="h",
        text_auto=".2f",
        title="Top 15 Crops by Historical Average Yield",
        color="Yield",
        color_continuous_scale=["#B7D9B5", "#237447", "#123D2B"]
    )

    fig.update_layout(coloraxis_showscale=False)
    chart_layout(fig, 520)

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "These indicators summarize the historical agricultural "
        "records available in the project dataset."
    )


# ==========================================
# 2. YIELD PREDICTION
# ==========================================
elif page == "🤖 Yield Prediction":

    page_header(
        "AI Crop Yield Prediction",
        "Generate a crop yield estimate using your farm and environmental conditions."
    )

    st.markdown(
        """
        <div class="about-card">
            <b>🤖 Machine Learning Prediction</b>
            <p>
            Provide the crop, location, season, area and climate details
            to generate an estimated yield using the trained Random Forest model.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("### 🌾 Crop and Location Details")

    col1, col2 = st.columns(2)

    with col1:

        crop = st.selectbox(
            "🌾 Select Crop",
            sorted(df["Crop"].dropna().unique())
        )

        state = st.selectbox(
            "📍 Select State",
            sorted(df["State"].dropna().unique())
        )

        season = st.selectbox(
            "🌦️ Select Season",
            sorted(df["Season"].dropna().unique())
        )

        year = st.number_input(
            "📅 Crop Year",
            min_value=int(df["Crop_Year"].min()),
            max_value=int(df["Crop_Year"].max()),
            value=int(df["Crop_Year"].max())
        )

    with col2:

        st.markdown("### 🌤️ Farm and Climate Conditions")

        area = st.number_input(
            "🌱 Cultivated Area",
            min_value=0.01,
            value=100.0
        )

        rainfall = st.number_input(
            "🌧️ Annual Rainfall",
            min_value=0.0,
            value=float(df["Annual_Rainfall"].median())
        )

        temperature = st.number_input(
            "🌡️ Average Temperature",
            value=float(df["Avg_Temperature"].median())
        )

    st.divider()

    if st.button(
        "🔮 Generate Yield Prediction",
        use_container_width=True
    ):

        # Keep the exact feature names and order used by the existing model.
        input_data = pd.DataFrame({
            "Crop": [crop],
            "State": [state],
            "Season": [season],
            "Crop_Year": [year],
            "Area": [area],
            "Annual_Rainfall": [rainfall],
            "Avg_Temperature": [temperature]
        })

        try:
            prediction = model.predict(input_data)[0]

            st.markdown(
                f"""
                <div class="result-card">
                    <div style="font-weight:700; color:#43815A;">
                        YOUR PREDICTED CROP YIELD
                    </div>
                    <div class="result-number">
                        {prediction:,.2f}
                    </div>
                    <p>Estimated yield from the trained Random Forest model</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.success("Prediction generated successfully!")

            st.info(
                "This is an analytical estimate based on historical data "
                "and the trained model. It is not a guaranteed agricultural "
                "outcome or a substitute for local agricultural guidance."
            )

        except Exception as e:
            st.error(f"Prediction could not be generated: {e}")


# ==========================================
# 3. CROP ANALYTICS
# ==========================================
elif page == "📊 Crop Analytics":

    page_header(
        "Crop Analytics",
        "Explore crop performance, rainfall patterns and state-wise agricultural insights."
    )

    selected_state = st.selectbox(
        "📍 Filter by State",
        ["All States"] + sorted(df["State"].dropna().unique())
    )

    if selected_state != "All States":
        filtered = df[df["State"] == selected_state].copy()
    else:
        filtered = df.copy()

    if filtered.empty:
        st.warning("No agricultural records are available for this selection.")

    else:

        st.markdown("### 📈 Selected Region Insights")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "🌾 Average Yield",
            f"{filtered['Yield'].mean():.2f}"
        )

        col2.metric(
            "🌧️ Average Rainfall",
            f"{filtered['Annual_Rainfall'].mean():,.0f}"
        )

        col3.metric(
            "🌱 Total Cultivated Area",
            f"{filtered['Area'].sum():,.0f}"
        )

        st.divider()

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("### 🌾 Crop-wise Yield")

            crop_data = (
                filtered.groupby("Crop", as_index=False)["Yield"]
                .mean()
                .sort_values("Yield", ascending=False)
                .head(15)
            )

            fig = px.bar(
                crop_data,
                x="Crop",
                y="Yield",
                title="Average Yield by Crop",
                color="Yield",
                color_continuous_scale=["#B7D9B5", "#237447"]
            )

            fig.update_layout(coloraxis_showscale=False)
            fig.update_xaxes(tickangle=-45)
            chart_layout(fig, 440)

            st.plotly_chart(fig, use_container_width=True)

        with col2:

            st.markdown("### 🌦️ Seasonal Analysis")

            season_data = (
                filtered.groupby("Season", as_index=False)["Yield"]
                .mean()
                .sort_values("Yield", ascending=False)
            )

            fig2 = px.bar(
                season_data,
                x="Season",
                y="Yield",
                title="Average Yield by Season",
                color="Yield",
                color_continuous_scale=["#B7D9B5", "#237447"]
            )

            fig2.update_layout(coloraxis_showscale=False)
            fig2.update_xaxes(tickangle=-30)
            chart_layout(fig2, 440)

            st.plotly_chart(fig2, use_container_width=True)

        st.markdown("### 🌧️ Rainfall vs Crop Yield")

        sample_data = filtered.sample(
            n=min(2000, len(filtered)),
            random_state=42
        )

        fig3 = px.scatter(
            sample_data,
            x="Annual_Rainfall",
            y="Yield",
            color="Season",
            hover_data=["Crop", "State"],
            title="Relationship Between Rainfall and Yield",
            opacity=0.65
        )

        chart_layout(fig3, 450)
        st.plotly_chart(fig3, use_container_width=True)

        st.markdown("### 📋 Agricultural Data Preview")

        st.dataframe(
            filtered.head(20),
            use_container_width=True,
            hide_index=True
        )


# ==========================================
# 4. ABOUT PROJECT
# ==========================================
else:

    page_header(
        "About My Farm",
        "Understanding the technology and purpose behind CropWise AI."
    )

    st.markdown(
        """
        <div class="hero">
            <div style="font-size:35px;">🌾</div>
            <h1>CropWise AI</h1>
            <p>
                A data analytics and machine learning project designed
                to explore historical crop yield patterns and provide
                analytical decision-support estimates.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("### 🎯 Project Objectives")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            <div class="about-card">
                <h3>🌱 Crop Analysis</h3>
                <p>Explore crop yield, agricultural area and rainfall trends.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            """
            <div class="about-card">
                <h3>🤖 Yield Estimation</h3>
                <p>Use machine learning to estimate crop yield from input conditions.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("### 🛠️ Technology Stack")

    technologies = [
        ("🐍 Python", "Data processing and machine learning"),
        ("🐼 Pandas", "Data cleaning and analysis"),
        ("🌲 Random Forest", "Crop yield regression model"),
        ("📊 Plotly", "Interactive data visualizations"),
        ("🖥️ Streamlit", "Interactive web application"),
        ("📈 Power BI", "Business intelligence and reporting"),
        ("🗄️ SQL", "Database querying and analysis")
    ]

    for tech, description in technologies:
        st.markdown(
            f"""
            <div class="about-card">
                <b>{tech}</b>
                <p>{description}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("### 🧠 Model Input Features")

    st.write(
        "The existing Random Forest model uses the following seven features:"
    )

    st.write(
        "Crop • State • Season • Crop Year • Area • Annual Rainfall • Average Temperature"
    )

    st.warning(
        "Model predictions are historical-data-based analytical estimates. "
        "They do not guarantee actual future crop yields or profitability."
    )

    st.success("🌱 My Farm – CropWise AI is ready!")


# ==========================================
# FOOTER
# ==========================================
footer()
