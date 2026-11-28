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
# 2. PROFESSIONAL THEME
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --navy: #183B42;
    --green: #16765A;
    --background: #F1F4F3;
    --border: #DCE5E2;
    --muted: #6C7D80;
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
    max-width: 1550px;
}

[data-testid="stSidebar"] {
    background: #142F35;
    border-right: 1px solid #29474A;
}

[data-testid="stSidebar"] * {
    color: #F2F7F5;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    font-size: 14px;
    font-weight: 550;
}

[data-testid="stSidebar"] hr {
    border-color: #40595A;
}

h1, h2, h3, h4 {
    color: var(--navy) !important;
    font-weight: 750 !important;
}

h1 { font-size: 29px !important; }
h2 { font-size: 22px !important; }
h3 { font-size: 17px !important; }

p {
    color: var(--muted);
}

.small-label {
    color: #16765A;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.5px;
    margin-bottom: 5px;
}

.page-subtitle {
    color: #6C7D80;
    font-size: 13px;
    margin-top: -8px;
    margin-bottom: 20px;
}

.top-banner {
    background: linear-gradient(110deg, #142F35, #20544F);
    padding: 25px 27px;
    border-radius: 13px;
    margin-bottom: 21px;
    border-left: 5px solid #C49A52;
}

.top-banner h2 {
    color: #FFFFFF !important;
    font-size: 26px !important;
    margin: 5px 0 7px 0;
}

.top-banner p {
    color: #D6E4E1;
    font-size: 13px;
    margin: 0;
}

[data-testid="stMetric"] {
    background: white;
    border: 1px solid var(--border);
    border-radius: 11px;
    padding: 15px;
    box-shadow: 0 2px 8px rgba(24, 59, 66, 0.05);
}

[data-testid="stMetricLabel"] {
    color: #6C7D80;
    font-size: 12px;
    font-weight: 650;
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

.stButton > button,
.stFormSubmitButton > button {
    background: #16765A;
    color: white;
    border: 1px solid #16765A;
    border-radius: 8px;
    font-weight: 700;
    min-height: 42px;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #183B42;
    border-color: #183B42;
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
    background: linear-gradient(110deg, #DCEDE6, #FFFFFF);
    border: 1px solid #C1D9CE;
    border-left: 5px solid #16765A;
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
    color: var(--navy) !important;
    margin: 0 0 7px 0;
    font-size: 15px;
}

.info-panel p {
    font-size: 13px;
    margin: 0;
}

.footer {
    border-top: 1px solid #DCE5E2;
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

    h1 { font-size: 23px !important; }

    .top-banner h2 {
        font-size: 21px !important;
    }
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. CHART COLOUR PALETTES
# =====================================================

CHART_COLORS = [
    "#16765A",
    "#2878A8",
    "#8064A2",
    "#C18A3D",
    "#B85C68",
    "#398F91",
    "#526B8A",
    "#78966B",
    "#A66B48",
    "#657A8C"
]

CONTINUOUS_COLORS = [
    [0, "#D9E9E3"],
    [0.5, "#398F91"],
    [1, "#183B42"]
]


# =====================================================
# 4. LOAD MODEL AND DATASET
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
# 5. COMMON FUNCTIONS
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
        margin=dict(l=18, r=18, t=55, b=40),
        font=dict(
            family="Inter",
            size=11,
            color="#53666A"
        ),
        title_font=dict(
            size=15,
            color="#183B42"
        ),
        paper_bgcolor="white",
        plot_bgcolor="white",
        legend=dict(
            bgcolor="rgba(255,255,255,0)",
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        hoverlabel=dict(
            bgcolor="#183B42",
            font_color="white",
            font_family="Inter"
        )
    )

    fig.update_xaxes(
        showgrid=False,
        linecolor="#DCE5E2",
        ticks="outside",
        tickfont=dict(size=10)
    )

    fig.update_yaxes(
        gridcolor="#E9EFEC",
        zeroline=False,
        tickfont=dict(size=10)
    )

    return fig


def show_chart(fig, height=370):
    style_chart(fig, height)

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "displayModeBar": False,
            "responsive": True
        }
    )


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
# 6. SIDEBAR NAVIGATION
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
        """
        <div style="
            font-size:11px;
            font-weight:800;
            letter-spacing:1.5px;">
            WORKSPACE
        </div>
        """,
        unsafe_allow_html=True
    )

    page = st.radio(
        "Navigation",
        [
            "🏠 Farm Overview",
            "🤖 Yield Prediction",
            "📊 Crop Analytics",
            "🗺️ State Insights",
            "ℹ️ About Project"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown(
        """
        <div style="
            background:#254F49;
            padding:13px;
            border-radius:9px;">
            <div style="font-size:11px;color:#B9D8D0;">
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
                color:#D3E5E1;
                margin-top:5px;">
                Machine Learning Enabled
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# =====================================================
# 7. FARM OVERVIEW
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

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("TOTAL RECORDS", f"{len(df):,}")
    c2.metric("UNIQUE CROPS", f"{df['Crop'].nunique():,}")
    c3.metric("STATES COVERED", f"{df['State'].nunique():,}")
    c4.metric("AVG. RAINFALL", f"{df['Annual_Rainfall'].mean():,.0f}")

    st.divider()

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
                color="Crop",
                color_discrete_sequence=CHART_COLORS,
                title="Top 15 Crops by Average Yield"
            )

            fig.update_layout(showlegend=False)
            show_chart(fig, 430)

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
                color_discrete_sequence=CHART_COLORS,
                title="Average Yield by Season"
            )

            fig2.update_layout(showlegend=False)
            show_chart(fig2, 430)

    with st.container(border=True):

        section_title(
            "Annual Agricultural Trends",
            "Historical average crop yield across available years."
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
            color_discrete_sequence=["#16765A"],
            title="Year-wise Average Crop Yield"
        )

        fig3.update_traces(
            line=dict(width=3),
            marker=dict(size=6)
        )

        show_chart(fig3, 350)


# =====================================================
# 8. YIELD PREDICTION
# =====================================================

elif page == "🤖 Yield Prediction":

    page_header(
        "Crop Yield Prediction",
        "Machine learning-based yield estimation using farm and climate inputs."
    )

    st.markdown(
        """
        <div class="info-panel">
            <h4>Random Forest Regression Model</h4>
            <p>
                Enter agricultural conditions to generate a yield estimate
                using your existing trained machine learning model.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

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

        # Preserve the original seven model input columns and order.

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
            st.error(f"Prediction could not be generated: {e}")


# =====================================================
# 9. CROP ANALYTICS
# =====================================================

elif page == "📊 Crop Analytics":

    page_header(
        "Crop Analytics",
        "Explore agricultural performance through interactive visualizations."
    )

    filter_col, info_col = st.columns([1, 2])

    with filter_col:
        selected_state = st.selectbox(
            "FILTER BY STATE",
            ["All States"] + sorted(df["State"].dropna().unique())
        )

    filtered = (
        df.copy()
        if selected_state == "All States"
        else df[df["State"] == selected_state].copy()
    )

    if filtered.empty:
        st.warning("No records found for this selection.")

    else:

        st.divider()

        section_title(
            "Regional Performance Indicators",
            f"Current analysis: {selected_state}"
        )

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

        left, right = st.columns(2)

        with left:
            with st.container(border=True):

                section_title("Crop-wise Performance")

                crop_data = (
                    filtered.groupby("Crop", as_index=False)["Yield"]
                    .mean()
                    .sort_values("Yield", ascending=False)
                    .head(15)
                    .sort_values("Yield")
                )

                fig = px.bar(
                    crop_data,
                    x="Yield",
                    y="Crop",
                    orientation="h",
                    color="Crop",
                    color_discrete_sequence=CHART_COLORS,
                    title="Average Yield by Crop"
                )

                fig.update_layout(showlegend=False)
                show_chart(fig, 400)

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
                    color_discrete_sequence=CHART_COLORS,
                    title="Average Yield by Season"
                )

                fig2.update_layout(showlegend=False)
                show_chart(fig2, 400)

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
                hover_data=["Crop", "State"],
                opacity=0.7,
                color_discrete_sequence=CHART_COLORS,
                title="Rainfall Distribution and Crop Yield"
            )

            fig3.update_traces(marker=dict(size=7))
            show_chart(fig3, 420)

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
# 10. STATE INSIGHTS - NEW PAGE
# =====================================================

elif page == "🗺️ State Insights":

    page_header(
        "State Insights",
        "Compare regional crop performance, rainfall and agricultural patterns."
    )

    st.markdown(
        """
        <div class="info-panel">
            <h4>Regional Agricultural Intelligence</h4>
            <p>
                Explore how average crop yield and rainfall differ
                across states using your historical agricultural dataset.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # STATE-WISE SUMMARY

    state_summary = (
        df.groupby("State", as_index=False)
        .agg(
            Average_Yield=("Yield", "mean"),
            Average_Rainfall=("Annual_Rainfall", "mean"),
            Total_Area=("Area", "sum"),
            Crop_Count=("Crop", "nunique"),
            Records=("Yield", "count")
        )
    )

    state_summary = state_summary.sort_values(
        "Average_Yield",
        ascending=False
    )

    st.divider()

    section_title("National Regional Indicators")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("STATES ANALYSED", f"{df['State'].nunique():,}")
    c2.metric("AVERAGE YIELD", f"{df['Yield'].mean():.2f}")
    c3.metric("AVERAGE RAINFALL", f"{df['Annual_Rainfall'].mean():,.0f}")
    c4.metric("TOTAL CROP RECORDS", f"{len(df):,}")

    st.divider()

    # STATE FILTER

    selected_states = st.multiselect(
        "SELECT STATES TO COMPARE",
        options=sorted(df["State"].dropna().unique()),
        default=sorted(df["State"].dropna().unique())[:min(8, df["State"].nunique())]
    )

    if selected_states:

        state_filtered = state_summary[
            state_summary["State"].isin(selected_states)
        ].copy()

        state_records = df[
            df["State"].isin(selected_states)
        ].copy()

        left, right = st.columns(2)

        with left:
            with st.container(border=True):

                section_title("State-wise Yield Ranking")

                ranking = state_filtered.sort_values(
                    "Average_Yield",
                    ascending=True
                )

                fig = px.bar(
                    ranking,
                    x="Average_Yield",
                    y="State",
                    orientation="h",
                    color="Average_Yield",
                    color_continuous_scale=CONTINUOUS_COLORS,
                    title="Average Yield by State",
                    labels={
                        "Average_Yield": "Average Yield",
                        "State": "State"
                    }
                )

                fig.update_layout(coloraxis_showscale=False)
                show_chart(fig, 430)

        with right:
            with st.container(border=True):

                section_title("Rainfall Comparison")

                rainfall_data = state_filtered.sort_values(
                    "Average_Rainfall",
                    ascending=False
                )

                fig2 = px.bar(
                    rainfall_data,
                    x="State",
                    y="Average_Rainfall",
                    color="Average_Rainfall",
                    color_continuous_scale=[
                        "#D9E9E3",
                        "#398F91",
                        "#2878A8"
                    ],
                    title="Average Annual Rainfall by State",
                    labels={
                        "Average_Rainfall": "Average Rainfall"
                    }
                )

                fig2.update_layout(
                    coloraxis_showscale=False
                )

                fig2.update_xaxes(tickangle=-35)
                show_chart(fig2, 430)

        # CROP COMPARISON

        with st.container(border=True):

            section_title(
                "State-wise Crop Performance",
                "Compare average crop yields across selected states."
            )

            crop_state_data = (
                state_records.groupby(
                    ["State", "Crop"],
                    as_index=False
                )["Yield"].mean()
            )

            top_crops = (
                crop_state_data.groupby("Crop")["Yield"]
                .mean()
                .sort_values(ascending=False)
                .head(10)
                .index
            )

            crop_state_data = crop_state_data[
                crop_state_data["Crop"].isin(top_crops)
            ]

            fig3 = px.bar(
                crop_state_data,
                x="Crop",
                y="Yield",
                color="State",
                barmode="group",
                color_discrete_sequence=CHART_COLORS,
                title="Average Yield of Top 10 Crops Across States"
            )

            fig3.update_xaxes(tickangle=-35)
            show_chart(fig3, 460)

        # HEATMAP

        with st.container(border=True):

            section_title(
                "Crop Performance Heatmap",
                "Colour intensity represents average crop yield."
            )

            heatmap_data = (
                crop_state_data.pivot(
                    index="Crop",
                    columns="State",
                    values="Yield"
                )
            )

            fig4 = px.imshow(
                heatmap_data,
                color_continuous_scale=CONTINUOUS_COLORS,
                aspect="auto",
                labels={
                    "x": "State",
                    "y": "Crop",
                    "color": "Average Yield"
                },
                title="Crop vs State Yield Comparison"
            )

            show_chart(fig4, 450)

        # SUMMARY TABLE

        with st.container(border=True):

            section_title("State Performance Summary")

            display_summary = state_filtered.copy()

            display_summary.columns = [
                "State",
                "Average Yield",
                "Average Rainfall",
                "Total Area",
                "Unique Crops",
                "Records"
            ]

            st.dataframe(
                display_summary.round(2),
                use_container_width=True,
                hide_index=True
            )

    else:
        st.info("Select at least one state to display regional insights.")


# =====================================================
# 11. ABOUT PROJECT
# =====================================================

elif page == "ℹ️ About Project":

    page_header(
        "About CropWise AI",
        "Project overview, technology architecture and machine learning methodology."
    )

    st.markdown(
        """
        <div class="top-banner">
            <h2>My Farm – CropWise AI</h2>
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
            st.markdown("### Agricultural Analysis")
            st.write(
                "Analyze crop yield, cultivated area, rainfall "
                "and seasonal patterns."
            )

    with c2:
        with st.container(border=True):
            st.markdown("### Machine Learning")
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
        feature_cols[i % 4].markdown(f"• {feature}")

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
# 12. COMMON FOOTER
# =====================================================

footer()
