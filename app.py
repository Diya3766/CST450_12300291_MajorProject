import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="CropWise AI | My Farm",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# 2. PROFESSIONAL DASHBOARD THEME
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --navy: #173B35;
    --green: #21845B;
    --teal: #258F91;
    --gold: #B99A52;
    --background: #F3F5F3;
    --white: #FFFFFF;
    --text: #263B35;
    --muted: #718078;
    --border: #E2E9E4;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: var(--background);
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 1rem;
    max-width: 1500px;
}

[data-testid="stSidebar"] {
    background: var(--navy);
    border-right: 1px solid #294E43;
}

[data-testid="stSidebar"] * {
    color: #F2F7F3;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    font-size: 14px;
    font-weight: 500;
}

[data-testid="stSidebar"] hr {
    border-color: #466258;
}

h1 {
    color: var(--navy);
    font-weight: 800;
    font-size: 29px;
}

h2 {
    color: var(--navy);
    font-weight: 700;
    font-size: 21px;
}

h3 {
    color: var(--navy);
    font-weight: 650;
    font-size: 17px;
}

p {
    color: var(--muted);
}

.small-label {
    color: var(--green);
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-bottom: 5px;
}

.page-subtitle {
    color: #718078;
    font-size: 13px;
    margin-top: -8px;
    margin-bottom: 20px;
}

.top-banner {
    background: linear-gradient(110deg, #173B35, #236B50);
    padding: 23px 26px;
    border-radius: 13px;
    margin-bottom: 20px;
    border-left: 5px solid #B99A52;
}

.top-banner h2 {
    color: white;
    font-size: 25px;
    margin: 0 0 7px 0;
}

.top-banner p {
    color: #D7E8DE;
    font-size: 13px;
    margin: 0;
}

[data-testid="stMetric"] {
    background: white;
    border: 1px solid var(--border);
    border-radius: 11px;
    padding: 14px 15px;
    box-shadow: 0 2px 7px rgba(25, 60, 45, 0.035);
}

[data-testid="stMetricLabel"] {
    color: #718078;
    font-size: 12px;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    color: var(--navy);
    font-size: 25px;
    font-weight: 800;
}

[data-testid="stPlotlyChart"] {
    background: white;
    border: 1px solid var(--border);
    border-radius: 11px;
    padding: 8px;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: var(--border);
    border-radius: 11px;
    background: white;
}

.stButton > button {
    background: var(--green);
    color: white;
    border: 1px solid var(--green);
    border-radius: 8px;
    font-weight: 650;
    min-height: 42px;
}

.stButton > button:hover {
    background: var(--navy);
    border-color: var(--navy);
    color: white;
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    border-radius: 7px;
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 9px;
}

.result-panel {
    background: linear-gradient(110deg, #E5F2EA, #FFFFFF);
    border: 1px solid #C6DDCE;
    border-left: 5px solid #21845B;
    padding: 22px;
    border-radius: 11px;
    margin: 15px 0;
}

.result-label {
    color: #547463;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1px;
}

.result-value {
    color: #17613F;
    font-size: 37px;
    font-weight: 800;
    margin: 7px 0;
}

.info-panel {
    background: white;
    border: 1px solid var(--border);
    padding: 17px;
    border-radius: 10px;
    margin-bottom: 12px;
}

.info-panel h4 {
    color: var(--navy);
    margin: 0 0 7px 0;
    font-size: 15px;
}

.info-panel p {
    font-size: 13px;
    margin: 0;
}

.footer {
    border-top: 1px solid #DFE6E0;
    text-align: center;
    color: #829087;
    font-size: 11px;
    padding: 16px 0 5px;
    margin-top: 25px;
}

@media(max-width: 768px) {
    .block-container {
        padding-top: 1rem;
        padding-left: 1rem;
        padding-right: 1rem;
    }

    h1 {
        font-size: 23px;
    }

    .top-banner h2 {
        font-size: 21px;
    }
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. LOAD EXISTING MODEL AND DATASET
# =====================================================

@st.cache_resource
def load_model():
    return joblib.load("Crop_Yield_Random_Forest_Model.pkl")


@st.cache_data
def load_data():
    return pd.read_csv("Crop_Yield_Cleaned.csv")


try:
    model = load_model()
    df = load_data()

except Exception as e:
    st.error(f"Unable to load project files: {e}")
    st.stop()


# Validate required dataset columns

required_columns = [
    "Crop",
    "State",
    "Season",
    "Crop_Year",
    "Area",
    "Annual_Rainfall",
    "Avg_Temperature",
    "Yield"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    st.error(f"Missing dataset columns: {missing_columns}")
    st.stop()

if df.empty:
    st.error("The agricultural dataset is empty.")
    st.stop()


# =====================================================
# 4. COMMON FUNCTIONS
# =====================================================

def page_header(title, subtitle):

    st.markdown(
        f"""
        <div class="small-label">MY FARM / CROPWISE AI</div>
        <h1>{title}</h1>
        <div class="page-subtitle">{subtitle}</div>
        """,
        unsafe_allow_html=True
    )


def section_title(title, subtitle=None):

    st.markdown(f"### {title}")

    if subtitle:
        st.caption(subtitle)


def style_chart(fig, height=370):

    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=15, r=15, t=55, b=35),
        font=dict(
            family="Inter",
            size=11,
            color="#53665C"
        ),
        title_font=dict(
            size=15,
            color="#173B35"
        ),
        paper_bgcolor="white",
        plot_bgcolor="white",
        legend=dict(
            bgcolor="rgba(255,255,255,0)"
        )
    )

    fig.update_xaxes(
        showgrid=False,
        linecolor="#E3EAE4"
    )

    fig.update_yaxes(
        gridcolor="#EDF1ED",
        zeroline=False
    )

    return fig


def footer():

    st.markdown(
        """
        <div class="footer">
            MY FARM | CROPWISE AI
            <br>
            Agricultural Intelligence & Data Analytics Platform
        </div>
        """,
        unsafe_allow_html=True
    )


# =====================================================
# 5. SIDEBAR NAVIGATION
# =====================================================

with st.sidebar:

    st.markdown(
        """
        <div style="padding:20px 5px 12px;">
            <div style="font-size:37px;">🌾</div>
            <div style="
                font-size:22px;
                font-weight:800;
                letter-spacing:1px;
                color:white;">
                CROPWISE AI
            </div>
            <div style="
                font-size:11px;
                color:#B8D3C2;
                letter-spacing:2px;">
                MY FARM ANALYTICS
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown(
        "<div style='font-size:11px; font-weight:800; "
        "letter-spacing:1.5px;'>WORKSPACE</div>",
        unsafe_allow_html=True
    )

    page = st.radio(
        "Navigation",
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
        <div style="
            background:#254F40;
            padding:13px;
            border-radius:9px;">
            <div style="font-size:11px;color:#B9D8C5;">
                PROJECT STATUS
            </div>
            <div style="
                font-size:14px;
                font-weight:700;
                color:white;
                margin-top:5px;">
                ● Analytics Dashboard
            </div>
            <div style="
                font-size:11px;
                color:#D3E5D8;
                margin-top:5px;">
                Machine Learning Enabled
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# =====================================================
# 6. FARM OVERVIEW
# =====================================================

if page == "🏠 Farm Overview":

    st.markdown(
        """
        <div class="top-banner">
            <div style="
                font-size:11px;
                font-weight:700;
                letter-spacing:2px;
                color:#D2E9D9;">
                AGRICULTURAL INTELLIGENCE
            </div>
            <h2>My Farm – CropWise AI</h2>
            <p>
                Monitor agricultural data, explore crop performance
                and understand historical yield patterns.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    section_title(
        "Agricultural Performance",
        "Key indicators calculated from your cleaned agricultural dataset."
    )

    # KPI CARDS

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric(
            "TOTAL RECORDS",
            f"{len(df):,}"
        )

    with c2:
        st.metric(
            "UNIQUE CROPS",
            f"{df['Crop'].nunique():,}"
        )

    with c3:
        st.metric(
            "STATES COVERED",
            f"{df['State'].nunique():,}"
        )

    with c4:
        st.metric(
            "AVG. RAINFALL",
            f"{df['Annual_Rainfall'].mean():,.0f}"
        )

    st.divider()

    # CHARTS

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            section_title("Crop Yield Ranking")

            crop_yield = (
                df.groupby("Crop", as_index=False)["Yield"]
                .mean()
                .sort_values("Yield", ascending=False)
                .head(15)
                .sort_values("Yield")
            )

            fig = px.bar(
                crop_yield,
                x="Yield",
                y="Crop",
                orientation="h",
                color="Yield",
                color_continuous_scale=[
                    "#C6DFD0",
                    "#21845B",
                    "#173B35"
                ],
                title="Top 15 Crops by Average Yield"
            )

            fig.update_layout(
                coloraxis_showscale=False
            )

            style_chart(fig, 430)

            st.plotly_chart(
                fig,
                use_container_width=True,
                config={"displayModeBar": False}
            )

    with right:

        with st.container(border=True):

            section_title("Seasonal Performance")

            season_data = (
                df.groupby("Season", as_index=False)["Yield"]
                .mean()
                .sort_values("Yield", ascending=False)
            )

            fig2 = px.bar(
                season_data,
                x="Season",
                y="Yield",
                color="Season",
                color_discrete_sequence=[
                    "#21845B",
                    "#258F91",
                    "#B99A52",
                    "#789C83"
                ],
                title="Average Yield by Season"
            )

            style_chart(fig2, 430)

            st.plotly_chart(
                fig2,
                use_container_width=True,
                config={"displayModeBar": False}
            )

    # SECOND ROW

    with st.container(border=True):

        section_title(
            "Annual Agricultural Trends",
            "Historical average crop yield across the available years."
        )

        yearly_data = (
            df.groupby("Crop_Year", as_index=False)["Yield"]
            .mean()
            .sort_values("Crop_Year")
        )

        fig3 = px.line(
            yearly_data,
            x="Crop_Year",
            y="Yield",
            markers=True,
            color_discrete_sequence=["#21845B"],
            title="Year-wise Average Crop Yield"
        )

        style_chart(fig3, 350)

        st.plotly_chart(
            fig3,
            use_container_width=True,
            config={"displayModeBar": False}
        )


# =====================================================
# 7. YIELD PREDICTION
# =====================================================

elif page == "🤖 Yield Prediction":

    page_header(
        "Crop Yield Prediction",
        "Machine learning-based yield estimation using farm and climate inputs."
    )

    st.markdown(
        """
        <div class="info-panel">
            <h4>🤖 Random Forest Regression Model</h4>
            <p>
                Enter agricultural conditions to generate a yield estimate
                using your existing trained machine learning model.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    # INPUT FORM

    with st.form("crop_prediction_form"):

        section_title("01. Crop & Location Information")

        c1, c2 = st.columns(2)

        with c1:

            crop = st.selectbox(
                "Select Crop",
                sorted(df["Crop"].dropna().unique())
            )

            state = st.selectbox(
                "Select State",
                sorted(df["State"].dropna().unique())
            )

        with c2:

            season = st.selectbox(
                "Select Season",
                sorted(df["Season"].dropna().unique())
            )

            year = st.number_input(
                "Crop Year",
                min_value=int(df["Crop_Year"].min()),
                max_value=int(df["Crop_Year"].max()),
                value=int(df["Crop_Year"].max()),
                step=1
            )

        st.divider()

        section_title("02. Farm & Climate Conditions")

        c3, c4, c5 = st.columns(3)

        with c3:

            area = st.number_input(
                "Cultivated Area",
                min_value=0.01,
                value=100.0
            )

        with c4:

            rainfall = st.number_input(
                "Annual Rainfall",
                min_value=0.0,
                value=float(df["Annual_Rainfall"].median())
            )

        with c5:

            temperature = st.number_input(
                "Average Temperature",
                value=float(df["Avg_Temperature"].median())
            )

        st.divider()

        submitted = st.form_submit_button(
            "GENERATE YIELD PREDICTION",
            use_container_width=True
        )

    if submitted:

        # IMPORTANT:
        # Preserve the original seven model input columns and their order.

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
                <div class="result-panel">
                    <div class="result-label">
                        MODEL PREDICTION RESULT
                    </div>
                    <div class="result-value">
                        {prediction:,.2f}
                    </div>
                    <div style="color:#63796C;font-size:12px;">
                        Estimated crop yield
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            r1, r2, r3 = st.columns(3)

            r1.metric("SELECTED CROP", crop)
            r2.metric("SELECTED STATE", state)
            r3.metric("SELECTED SEASON", season)

            st.success(
                "Your crop yield estimate has been generated successfully."
            )

            st.info(
                "This estimate is based on historical data and the trained "
                "Random Forest model. Actual yield may differ depending on "
                "local farming conditions and other factors."
            )

            with st.expander("View prediction input details"):

                st.dataframe(
                    input_data,
                    use_container_width=True,
                    hide_index=True
                )

        except Exception as e:

            st.error(
                f"Prediction could not be generated: {e}"
            )


# =====================================================
# 8. CROP ANALYTICS
# =====================================================

elif page == "📊 Crop Analytics":

    page_header(
        "Crop Analytics",
        "Explore agricultural performance through interactive visualizations."
    )

    # STATE FILTER

    filter_col, info_col = st.columns([1, 2])

    with filter_col:

        selected_state = st.selectbox(
            "FILTER BY STATE",
            ["All States"] +
            sorted(df["State"].dropna().unique())
        )

    if selected_state == "All States":

        filtered = df.copy()

    else:

        filtered = df[
            df["State"] == selected_state
        ].copy()

    if filtered.empty:

        st.warning(
            "No records found for this selection."
        )

    else:

        st.divider()

        section_title(
            "Regional Performance Indicators",
            f"Current analysis: {selected_state}"
        )

        # KPI CARDS

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "AVERAGE YIELD",
            f"{filtered['Yield'].mean():.2f}"
        )

        c2.metric(
            "AVERAGE RAINFALL",
            f"{filtered['Annual_Rainfall'].mean():,.0f}"
        )

        c3.metric(
            "TOTAL CULTIVATED AREA",
            f"{filtered['Area'].sum():,.0f}"
        )

        st.divider()

        # CROP AND SEASON ANALYSIS

        left, right = st.columns(2)

        with left:

            with st.container(border=True):

                section_title("Crop-wise Performance")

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
                    color="Yield",
                    color_continuous_scale=[
                        "#C6DFD0",
                        "#21845B"
                    ],
                    title="Average Yield by Crop"
                )

                fig.update_layout(
                    coloraxis_showscale=False
                )

                fig.update_xaxes(tickangle=-40)

                style_chart(fig, 390)

                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    config={"displayModeBar": False}
                )

        with right:

            with st.container(border=True):

                section_title("Seasonal Analysis")

                season_data = (
                    filtered.groupby("Season", as_index=False)["Yield"]
                    .mean()
                    .sort_values("Yield", ascending=False)
                )

                fig2 = px.bar(
                    season_data,
                    x="Season",
                    y="Yield",
                    color="Season",
                    color_discrete_sequence=[
                        "#21845B",
                        "#258F91",
                        "#B99A52",
                        "#789C83"
                    ],
                    title="Average Yield by Season"
                )

                style_chart(fig2, 390)

                st.plotly_chart(
                    fig2,
                    use_container_width=True,
                    config={"displayModeBar": False}
                )

        # RAINFALL ANALYSIS

        with st.container(border=True):

            section_title(
                "Rainfall vs Yield Analysis",
                "Explore the relationship between annual rainfall and crop yield."
            )

            sample_data = filtered.sample(
                n=min(2000, len(filtered)),
                random_state=42
            )

            fig3 = px.scatter(
                sample_data,
                x="Annual_Rainfall",
                y="Yield",
                color="Season",
                hover_data=[
                    "Crop",
                    "State"
                ],
                opacity=0.65,
                color_discrete_sequence=[
                    "#21845B",
                    "#258F91",
                    "#B99A52",
                    "#789C83"
                ],
                title="Rainfall Distribution and Crop Yield"
            )

            style_chart(fig3, 420)

            st.plotly_chart(
                fig3,
                use_container_width=True,
                config={"displayModeBar": False}
            )

        # DATA TABLE

        with st.container(border=True):

            section_title(
                "Agricultural Dataset Preview",
                "First 20 records after applying the selected state filter."
            )

            st.dataframe(
                filtered.head(20),
                use_container_width=True,
                hide_index=True
            )


# =====================================================
# 9. ABOUT PROJECT
# =====================================================

elif page == "ℹ️ About Project":

    page_header(
        "About CropWise AI",
        "Project overview, technology architecture and machine learning methodology."
    )

    st.markdown(
        """
        <div class="top-banner">
            <h2>🌾 My Farm – CropWise AI</h2>
            <p>
                An agricultural data analytics and machine learning
                platform designed to study crop yield patterns
                and generate analytical yield estimates.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    section_title("Project Overview")

    st.write(
        """
        CropWise AI is a final-year data analytics and machine learning
        project focused on understanding historical agricultural data.

        The platform combines data analysis, interactive visualizations
        and a trained Random Forest Regression model to support
        data-driven exploration of crop yield patterns.
        """
    )

    st.divider()

    section_title("Project Objectives")

    c1, c2 = st.columns(2)

    with c1:

        with st.container(border=True):

            st.markdown("### 🌱 Agricultural Analysis")

            st.write(
                "Analyze crop yield, cultivated area, rainfall "
                "and seasonal patterns."
            )

    with c2:

        with st.container(border=True):

            st.markdown("### 🤖 Machine Learning")

            st.write(
                "Estimate crop yield using the existing trained "
                "Random Forest Regression model."
            )

    st.divider()

    section_title("Technology Stack")

    technologies = [
        ("Python", "Programming and analytical processing"),
        ("Pandas", "Data cleaning and manipulation"),
        ("Scikit-learn", "Machine learning model development"),
        ("Random Forest", "Regression-based yield estimation"),
        ("Streamlit", "Interactive dashboard development"),
        ("Plotly", "Interactive charts and visualizations"),
        ("SQL", "Data querying and analysis"),
        ("Power BI", "Business intelligence reporting")
    ]

    for i in range(0, len(technologies), 2):

        c1, c2 = st.columns(2)

        for col, item in zip(
            [c1, c2],
            technologies[i:i+2]
        ):

            with col:

                with st.container(border=True):

                    st.markdown(f"*{item[0]}*")

                    st.caption(item[1])

    st.divider()

    section_title("Machine Learning Model")

    st.write(
        """
        The project uses a Random Forest Regression model.

        The seven model input features are:
        """
    )

    features = [
        "Crop",
        "State",
        "Season",
        "Crop Year",
        "Area",
        "Annual Rainfall",
        "Average Temperature"
    ]

    feature_cols = st.columns(4)

    for i, feature in enumerate(features):

        feature_cols[i % 4].markdown(
            f"• {feature}"
        )

    st.divider()

    section_title("Dataset Information")

    c1, c2, c3 = st.columns(3)

    c1.metric("DATA RECORDS", f"{len(df):,}")

    c2.metric("UNIQUE CROPS", f"{df['Crop'].nunique():,}")

    c3.metric("STATES", f"{df['State'].nunique():,}")

    st.warning(
        "Predictions are analytical estimates based on historical data. "
        "They are not guaranteed agricultural outcomes, profitability "
        "recommendations or a replacement for expert local guidance."
    )

    st.success(
        "CropWise AI | Agricultural Data Analytics & Decision Support"
    )


# =====================================================
# 10. COMMON FOOTER
# =====================================================

footer()
