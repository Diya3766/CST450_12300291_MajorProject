import numpy as np
import pandas as pd
import joblib
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="CropWise AI | My Farm",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =====================================================
# 2. DESIGN TOKENS + THEME
# Ink navy sidebar, cool grey canvas, indigo primary, wheat-gold highlight
# =====================================================

INK = "#0F1B2D"
SLATE = "#475467"
MUTED = "#667085"
CANVAS = "#F4F6FA"
BORDER = "#E3E8EF"
PRIMARY = "#2F5BEA"
TEAL = "#0F9D8A"
WHEAT = "#E8A317"
RED = "#E5484D"

CHART_COLORS = [
    "#2F5BEA", "#0F9D8A", "#E8A317", "#7C4DFF", "#E5484D",
    "#14A3C7", "#8B9A46", "#C2410C", "#64748B", "#D946A8",
]
BLUE_SCALE = [[0, "#EAF0FF"], [0.5, "#7FA0F5"], [1, "#1E3A8A"]]
WARM_SCALE = [[0, "#FFF4D6"], [0.5, "#F2B63D"], [1, "#B45309"]]
DIVERGING = [[0, "#E5484D"], [0.5, "#F4F6FA"], [1, "#2F5BEA"]]

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Manrope', sans-serif;
}

.stApp { background: #F4F6FA; }

.block-container {
    padding-top: 1.6rem;
    padding-bottom: 1.2rem;
    max-width: 1500px;
}

header[data-testid="stHeader"] { background: transparent; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
    background: #0F1B2D;
    border-right: none;
}
[data-testid="stSidebar"] * { color: #D5DCE8; }
[data-testid="stSidebar"] hr { border-color: #24344B; }

[data-testid="stSidebar"] [role="radiogroup"] { gap: 4px; }
[data-testid="stSidebar"] [role="radiogroup"] label {
    padding: 10px 14px;
    border-radius: 8px;
    width: 100%;
    transition: background .15s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: #1B2B44; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: #2F5BEA;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) * { color: #FFFFFF; }
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child { display: none; }
[data-testid="stSidebar"] [role="radiogroup"] label p {
    font-size: 14px; font-weight: 600; margin: 0;
}

/* ---------- Typography ---------- */
h1, h2, h3, h4 { color: #0F1B2D !important; letter-spacing: -0.01em; }
h1 { font-size: 30px !important; font-weight: 800 !important; }
h3 { font-size: 17px !important; font-weight: 700 !important; }
p, .stCaption, [data-testid="stCaptionContainer"] { color: #667085; }

.page-head { margin-bottom: 22px; }
.page-head h1 { margin: 0 0 4px 0; padding: 0; }
.page-head p { margin: 0; font-size: 14px; color: #667085; }

/* ---------- KPI cards ---------- */
.kpi {
    background: #FFFFFF;
    border: 1px solid #E3E8EF;
    border-radius: 12px;
    padding: 16px 18px;
    height: 100%;
}
.kpi .k-label { font-size: 12.5px; font-weight: 600; color: #667085; }
.kpi .k-value { font-size: 28px; font-weight: 800; color: #0F1B2D; margin: 4px 0 2px; line-height: 1.15; }
.kpi .k-note { font-size: 12px; color: #667085; }
.kpi.accent { border-top: 3px solid #2F5BEA; }
.kpi.gold   { border-top: 3px solid #E8A317; }
.kpi.teal   { border-top: 3px solid #0F9D8A; }

/* ---------- Containers ---------- */
[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: #E3E8EF;
    border-radius: 12px;
    background: #FFFFFF;
}

[data-testid="stPlotlyChart"] { border-radius: 8px; }

/* ---------- Tabs ---------- */
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid #E3E8EF; }
.stTabs [data-baseweb="tab"] {
    height: 42px; padding: 0 16px; font-weight: 600; color: #667085;
}
.stTabs [aria-selected="true"] { color: #2F5BEA; }

/* ---------- Inputs & buttons ---------- */
.stButton > button,
.stFormSubmitButton > button,
.stDownloadButton > button {
    background: #2F5BEA;
    color: #FFFFFF;
    border: 1px solid #2F5BEA;
    border-radius: 8px;
    font-weight: 700;
    min-height: 44px;
}
.stButton > button:hover,
.stFormSubmitButton > button:hover,
.stDownloadButton > button:hover {
    background: #1E3FBF;
    border-color: #1E3FBF;
    color: #FFFFFF;
}
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div { border-radius: 8px; }

[data-testid="stDataFrame"] { border: 1px solid #E3E8EF; border-radius: 10px; }

/* ---------- Result panel ---------- */
.result {
    background: #0F1B2D;
    border-radius: 14px;
    padding: 24px 26px;
    color: #FFFFFF;
    border-left: 6px solid #E8A317;
    margin: 6px 0 18px;
}
.result .r-label { font-size: 13px; color: #9FB0C9; font-weight: 600; }
.result .r-value { font-size: 44px; font-weight: 800; color: #FFFFFF; margin: 4px 0; line-height: 1.1; }
.result .r-note { font-size: 13px; color: #C5D1E4; }

.callout {
    background: #FFFFFF;
    border: 1px solid #E3E8EF;
    border-left: 4px solid #2F5BEA;
    border-radius: 10px;
    padding: 14px 18px;
    margin-bottom: 18px;
}
.callout b { color: #0F1B2D; }
.callout span { color: #667085; font-size: 13.5px; }

.footer {
    border-top: 1px solid #E3E8EF;
    text-align: center;
    color: #98A2B3;
    font-size: 12px;
    padding: 16px 0 4px;
    margin-top: 28px;
}

@media (max-width: 768px) {
    .block-container { padding-left: 1rem; padding-right: 1rem; }
    h1 { font-size: 24px !important; }
    .kpi .k-value { font-size: 23px; }
}
</style>
""",
    unsafe_allow_html=True,
)

# =====================================================
# 3. LOAD MODEL AND DATASET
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
    "Crop", "State", "Season", "Crop_Year", "Area",
    "Annual_Rainfall", "Avg_Temperature", "Yield",
]
missing_columns = [c for c in required_columns if c not in df.columns]
if missing_columns:
    st.error(f"Missing dataset columns: {missing_columns}")
    st.stop()
if df.empty:
    st.error("The agricultural dataset is empty.")
    st.stop()

# =====================================================
# 4. HELPERS
# =====================================================


def page_header(title, subtitle):
    st.markdown(
        f'<div class="page-head"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def section_title(title, subtitle=None):
    st.markdown(f"### {title}")
    if subtitle:
        st.caption(subtitle)


def kpi(label, value, note="", tone=""):
    return (
        f'<div class="kpi {tone}"><div class="k-label">{label}</div>'
        f'<div class="k-value">{value}</div>'
        f'<div class="k-note">{note}</div></div>'
    )


def callout(title, text):
    st.markdown(
        f'<div class="callout"><b>{title}</b><br><span>{text}</span></div>',
        unsafe_allow_html=True,
    )


def style_chart(fig, height=360):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=16, r=16, t=48, b=36),
        font=dict(family="Manrope", size=12, color="#475467"),
        title_font=dict(size=15, color="#0F1B2D"),
        paper_bgcolor="white",
        plot_bgcolor="white",
        legend=dict(
            bgcolor="rgba(255,255,255,0)",
            orientation="h",
            yanchor="bottom", y=1.02,
            xanchor="right", x=1,
        ),
        hoverlabel=dict(bgcolor="#0F1B2D", font_color="white", font_family="Manrope"),
    )
    axis_text = dict(size=12, color="#344054")
    axis_title = dict(font=dict(size=12, color="#344054"))
    fig.update_xaxes(
        showgrid=False, linecolor="#98A2B3", showline=True,
        ticks="outside", tickcolor="#98A2B3",
        tickfont=axis_text, title=axis_title, automargin=True,
    )
    fig.update_yaxes(
        gridcolor="#EEF1F6", zeroline=False, showline=True, linecolor="#98A2B3",
        ticks="outside", tickcolor="#98A2B3",
        tickfont=axis_text, title=axis_title, automargin=True,
    )
    fig.update_layout(legend_font=dict(color="#344054", size=12))
    return fig


def show_chart(fig, height=360, key=None):
    style_chart(fig, height)
    st.plotly_chart(
        fig,
        use_container_width=True,
        key=key,
        theme=None,  # use our own light styling, not Streamlit's theme override
        config={"displayModeBar": False, "responsive": True},
    )


def clip_top(data, col="Yield", q=0.98):
    """Trim extreme outliers so skewed yields stay readable in charts."""
    return data[data[col] <= data[col].quantile(q)]


def footer():
    st.markdown(
        '<div class="footer">My Farm · CropWise AI · '
        "Agricultural analytics and yield prediction</div>",
        unsafe_allow_html=True,
    )


# =====================================================
# 5. SIDEBAR
# =====================================================

with st.sidebar:
    st.markdown(
        """
        <div style="padding:18px 4px 6px;">
            <div style="font-size:30px;">🌾</div>
            <div style="font-size:21px;font-weight:800;color:#FFFFFF;margin-top:4px;">
                CropWise AI
            </div>
            <div style="font-size:12.5px;color:#8EA0BC;margin-top:2px;">
                Farm analytics workspace
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

    page = st.radio(
        "Navigation",
        ["Overview", "Yield Prediction", "Crop Analytics", "State Insights", "About"],
        label_visibility="collapsed",
    )

    st.divider()

    st.markdown(
        f"""
        <div style="background:#16253B;border-radius:10px;padding:14px;">
            <div style="font-size:12px;color:#8EA0BC;">Dataset</div>
            <div style="font-size:15px;font-weight:700;color:#FFFFFF;margin-top:3px;">
                {len(df):,} records
            </div>
            <div style="font-size:12px;color:#8EA0BC;margin-top:3px;">
                {int(df['Crop_Year'].min())} – {int(df['Crop_Year'].max())} ·
                {df['State'].nunique()} states
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# =====================================================
# 6. OVERVIEW
# =====================================================

if page == "Overview":

    page_header(
        "Farm Overview",
        "A snapshot of crop performance, seasons, regions and climate across your dataset.",
    )

    cols = st.columns(5)
    cards = [
        ("Total records", f"{len(df):,}", "Rows in cleaned dataset", "accent"),
        ("Crops", f"{df['Crop'].nunique():,}", "Unique crop types", ""),
        ("States", f"{df['State'].nunique():,}", "Regions covered", ""),
        ("Average yield", f"{df['Yield'].mean():.2f}", "Across all records", "gold"),
        ("Average rainfall", f"{df['Annual_Rainfall'].mean():,.0f}", "Annual, per record", "teal"),
    ]
    for col, (a, b, c, d) in zip(cols, cards):
        col.markdown(kpi(a, b, c, d), unsafe_allow_html=True)

    st.write("")

    best_crop = df.groupby("Crop")["Yield"].mean().idxmax()
    best_state = df.groupby("State")["Yield"].mean().idxmax()
    best_season = df.groupby("Season")["Yield"].mean().idxmax()
    best_year = df.groupby("Crop_Year")["Yield"].mean().idxmax()

    h = st.columns(4)
    h[0].markdown(kpi("Highest-yield crop", best_crop, "By average yield"), unsafe_allow_html=True)
    h[1].markdown(kpi("Highest-yield state", best_state, "By average yield"), unsafe_allow_html=True)
    h[2].markdown(kpi("Best season", best_season, "By average yield"), unsafe_allow_html=True)
    h[3].markdown(kpi("Peak year", f"{int(best_year)}", "By average yield"), unsafe_allow_html=True)

    st.write("")

    # Row 1: yearly trend + season share
    left, right = st.columns([2, 1])

    with left:
        with st.container(border=True):
            section_title("Yield trend over time", "Average yield per crop year.")
            yearly = df.groupby("Crop_Year", as_index=False)["Yield"].mean()
            fig = px.area(yearly, x="Crop_Year", y="Yield", markers=True,
                          color_discrete_sequence=[PRIMARY])
            fig.update_traces(line=dict(width=3), fillcolor="rgba(47,91,234,0.12)")
            show_chart(fig, 350)

    with right:
        with st.container(border=True):
            section_title("Records by season", "Share of all records.")
            season_share = df["Season"].value_counts().reset_index()
            season_share.columns = ["Season", "Records"]
            fig = px.pie(season_share, names="Season", values="Records", hole=0.6,
                         color_discrete_sequence=CHART_COLORS)
            fig.update_traces(textposition="inside", textinfo="percent")
            show_chart(fig, 350)

    # Row 2: top crops + treemap
    left, right = st.columns(2)

    with left:
        with st.container(border=True):
            section_title("Top crops", "Average yield, highest 12.")
            crop_yield = (
                df.groupby("Crop", as_index=False)["Yield"].mean()
                .sort_values("Yield", ascending=False).head(12)
                .sort_values("Yield")
            )
            fig = px.bar(crop_yield, x="Yield", y="Crop", orientation="h",
                         color="Yield", color_continuous_scale=BLUE_SCALE)
            fig.update_layout(coloraxis_showscale=False)
            show_chart(fig, 420)

    with right:
        with st.container(border=True):
            section_title("Cultivated area by state", "Box size is total area; colour is average yield.")
            state_sum = df.groupby("State", as_index=False).agg(
                Total_Area=("Area", "sum"), Average_Yield=("Yield", "mean")
            )
            fig = px.treemap(state_sum, path=["State"], values="Total_Area",
                             color="Average_Yield", color_continuous_scale=WARM_SCALE)
            fig.update_traces(textinfo="label+percent root")
            show_chart(fig, 420)

    # Row 3: distribution + season box
    left, right = st.columns(2)

    with left:
        with st.container(border=True):
            section_title("Yield distribution", "Top 2% of values trimmed for readability.")
            fig = px.histogram(clip_top(df), x="Yield", nbins=45,
                               color_discrete_sequence=[TEAL])
            fig.update_layout(bargap=0.05, yaxis_title="Records")
            show_chart(fig, 360)

    with right:
        with st.container(border=True):
            section_title("Yield spread by season", "Median, quartiles and range.")
            fig = px.box(clip_top(df), x="Season", y="Yield", color="Season",
                         color_discrete_sequence=CHART_COLORS)
            fig.update_layout(showlegend=False)
            show_chart(fig, 360)

    # Row 4: climate + area over time
    left, right = st.columns(2)

    with left:
        with st.container(border=True):
            section_title("Climate by year", "Average rainfall and temperature.")
            clim = df.groupby("Crop_Year", as_index=False).agg(
                Rainfall=("Annual_Rainfall", "mean"),
                Temperature=("Avg_Temperature", "mean"),
            )
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_trace(go.Bar(x=clim["Crop_Year"], y=clim["Rainfall"], name="Rainfall",
                                 marker_color="#BFD0FA"), secondary_y=False)
            fig.add_trace(go.Scatter(x=clim["Crop_Year"], y=clim["Temperature"],
                                     name="Temperature", mode="lines+markers",
                                     line=dict(color=WHEAT, width=3)), secondary_y=True)
            fig.update_yaxes(title_text="Rainfall", secondary_y=False)
            fig.update_yaxes(title_text="Temperature", secondary_y=True, showgrid=False)
            show_chart(fig, 360)

    with right:
        with st.container(border=True):
            section_title("Cultivated area by year", "Total area recorded each year.")
            area_year = df.groupby("Crop_Year", as_index=False)["Area"].sum()
            fig = px.bar(area_year, x="Crop_Year", y="Area",
                         color_discrete_sequence=[TEAL])
            show_chart(fig, 360)

# =====================================================
# 7. YIELD PREDICTION
# =====================================================

elif page == "Yield Prediction":

    page_header(
        "Crop Yield Prediction",
        "Estimate yield from crop, location and climate inputs, then see how it compares with history.",
    )

    callout(
        "Random Forest regression model",
        "Enter your conditions below. Charts after the result show how the estimate "
        "compares with historical yields and how it responds to rainfall and temperature.",
    )

    with st.form("crop_prediction_form"):
        section_title("Crop and location")
        c1, c2 = st.columns(2)
        with c1:
            crop = st.selectbox("Crop", sorted(df["Crop"].dropna().unique()))
            state = st.selectbox("State", sorted(df["State"].dropna().unique()))
        with c2:
            season = st.selectbox("Season", sorted(df["Season"].dropna().unique()))
            year = st.number_input(
                "Crop year",
                min_value=int(df["Crop_Year"].min()),
                max_value=int(df["Crop_Year"].max()),
                value=int(df["Crop_Year"].max()),
                step=1,
            )

        st.divider()
        section_title("Farm and climate")
        c3, c4, c5 = st.columns(3)
        with c3:
            area = st.number_input("Cultivated area", min_value=0.01, value=100.0)
        with c4:
            rainfall = st.number_input(
                "Annual rainfall", min_value=0.0,
                value=float(df["Annual_Rainfall"].median()),
            )
        with c5:
            temperature = st.number_input(
                "Average temperature", value=float(df["Avg_Temperature"].median())
            )

        submitted = st.form_submit_button("Generate yield prediction", use_container_width=True)

    if submitted:
        input_data = pd.DataFrame({
            "Crop": [crop],
            "State": [state],
            "Season": [season],
            "Crop_Year": [year],
            "Area": [area],
            "Annual_Rainfall": [rainfall],
            "Avg_Temperature": [temperature],
        })

        try:
            prediction = float(model.predict(input_data)[0])
        except Exception as e:
            st.error(f"Prediction could not be generated: {e}")
            st.stop()

        crop_hist = df[df["Crop"] == crop]["Yield"]
        crop_avg = crop_hist.mean()
        pct = float((crop_hist < prediction).mean() * 100)
        diff = ((prediction - crop_avg) / crop_avg * 100) if crop_avg else 0

        st.write("")
        st.markdown(
            f"""
            <div class="result">
                <div class="r-label">Estimated yield for {crop} in {state} ({season})</div>
                <div class="r-value">{prediction:,.2f}</div>
                <div class="r-note">
                    {abs(diff):.1f}% {'above' if diff >= 0 else 'below'} the historical average
                    for this crop · higher than {pct:.0f}% of past records
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Row 1: gauge + benchmark comparison
        left, right = st.columns(2)

        with left:
            with st.container(border=True):
                section_title("Where this estimate sits", "Against all historical yields of this crop.")
                p25, p75, p95 = crop_hist.quantile([0.25, 0.75, 0.95])
                max_val = max(prediction, p95) * 1.15
                gauge = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=prediction,
                    number=dict(valueformat=",.2f"),
                    delta=dict(reference=float(crop_avg), valueformat=",.2f"),
                    gauge=dict(
                        axis=dict(range=[0, max_val]),
                        bar=dict(color=PRIMARY),
                        steps=[
                            dict(range=[0, p25], color="#FBE4E5"),
                            dict(range=[p25, p75], color="#EEF1F6"),
                            dict(range=[p75, max_val], color="#DDF3EF"),
                        ],
                        threshold=dict(line=dict(color=WHEAT, width=4), value=float(crop_avg)),
                    ),
                ))
                show_chart(gauge, 340)
                st.caption("Red: bottom quarter · Grey: middle half · Green: top quarter. "
                           "Gold line marks the crop's historical average.")

        with right:
            with st.container(border=True):
                section_title("Compared with benchmarks", "Average historical yields.")
                bench = [("Your estimate", prediction), (f"All {crop}", crop_avg)]
                cs = df[(df["Crop"] == crop) & (df["State"] == state)]["Yield"]
                if len(cs):
                    bench.append((f"{crop} in {state}", cs.mean()))
                cse = df[(df["Crop"] == crop) & (df["Season"] == season)]["Yield"]
                if len(cse):
                    bench.append((f"{crop}, {season}", cse.mean()))
                bench_df = pd.DataFrame(bench, columns=["Benchmark", "Yield"])
                fig = px.bar(bench_df, x="Benchmark", y="Yield", color="Benchmark",
                             color_discrete_sequence=[WHEAT, PRIMARY, TEAL, "#7C4DFF"],
                             text_auto=".2f")
                fig.update_layout(showlegend=False)
                show_chart(fig, 340)

        # Row 2: distribution with marker + yearly history
        left, right = st.columns(2)

        with left:
            with st.container(border=True):
                section_title("Historical yield distribution", f"All {crop} records.")
                fig = px.histogram(crop_hist, x="Yield", nbins=35,
                                   color_discrete_sequence=["#9DB4F5"])
                fig.add_vline(x=prediction, line_color=WHEAT, line_width=3,
                              annotation_text="Estimate", annotation_position="top")
                fig.update_layout(yaxis_title="Records", showlegend=False)
                show_chart(fig, 340)

        with right:
            with st.container(border=True):
                section_title("Yield history", f"{crop} average by year, with your estimate.")
                hist_y = df[df["Crop"] == crop].groupby("Crop_Year", as_index=False)["Yield"].mean()
                fig = px.line(hist_y, x="Crop_Year", y="Yield", markers=True,
                              color_discrete_sequence=[PRIMARY])
                fig.add_trace(go.Scatter(x=[year], y=[prediction], mode="markers",
                                         name="Estimate",
                                         marker=dict(size=14, color=WHEAT,
                                                     line=dict(color="white", width=2))))
                show_chart(fig, 340)

        # Row 3: what-if sweeps
        st.write("")
        section_title("What-if analysis",
                      "How the model's estimate changes as one input varies and the rest stay fixed.")

        def sweep(col, values):
            d = pd.concat([input_data] * len(values), ignore_index=True)
            d[col] = values
            return model.predict(d)

        left, right = st.columns(2)

        with left:
            with st.container(border=True):
                rain_vals = np.linspace(df["Annual_Rainfall"].quantile(0.02),
                                        df["Annual_Rainfall"].quantile(0.98), 25)
                try:
                    rain_pred = sweep("Annual_Rainfall", rain_vals)
                    fig = px.line(x=rain_vals, y=rain_pred, markers=True,
                                  labels={"x": "Annual rainfall", "y": "Predicted yield"},
                                  title="Predicted yield vs rainfall",
                                  color_discrete_sequence=[TEAL])
                    fig.add_trace(go.Scatter(x=[rainfall], y=[prediction], mode="markers",
                                             name="Your input",
                                             marker=dict(size=13, color=WHEAT,
                                                         line=dict(color="white", width=2))))
                    show_chart(fig, 340)
                except Exception as e:
                    st.warning(f"Rainfall sensitivity unavailable: {e}")

        with right:
            with st.container(border=True):
                temp_vals = np.linspace(df["Avg_Temperature"].quantile(0.02),
                                        df["Avg_Temperature"].quantile(0.98), 25)
                try:
                    temp_pred = sweep("Avg_Temperature", temp_vals)
                    fig = px.line(x=temp_vals, y=temp_pred, markers=True,
                                  labels={"x": "Average temperature", "y": "Predicted yield"},
                                  title="Predicted yield vs temperature",
                                  color_discrete_sequence=[RED])
                    fig.add_trace(go.Scatter(x=[temperature], y=[prediction], mode="markers",
                                             name="Your input",
                                             marker=dict(size=13, color=WHEAT,
                                                         line=dict(color="white", width=2))))
                    show_chart(fig, 340)
                except Exception as e:
                    st.warning(f"Temperature sensitivity unavailable: {e}")

        st.info(
            "This estimate comes from historical data and a trained Random Forest model. "
            "Actual yield depends on local conditions, inputs and management."
        )

        with st.expander("Prediction input details"):
            st.dataframe(input_data, use_container_width=True, hide_index=True)

# =====================================================
# 8. CROP ANALYTICS
# =====================================================

elif page == "Crop Analytics":

    page_header(
        "Crop Analytics",
        "Filter by state and years, then explore performance, trends and relationships.",
    )

    f1, f2 = st.columns([1, 2])
    with f1:
        selected_state = st.selectbox(
            "State", ["All states"] + sorted(df["State"].dropna().unique())
        )
    with f2:
        y_min, y_max = int(df["Crop_Year"].min()), int(df["Crop_Year"].max())
        if y_min < y_max:
            year_range = st.slider("Crop years", y_min, y_max, (y_min, y_max))
        else:
            year_range = (y_min, y_max)

    filtered = df[df["Crop_Year"].between(year_range[0], year_range[1])].copy()
    if selected_state != "All states":
        filtered = filtered[filtered["State"] == selected_state]

    if filtered.empty:
        st.warning("No records match these filters. Try a wider year range or a different state.")
    else:
        st.write("")
        k = st.columns(4)
        k[0].markdown(kpi("Average yield", f"{filtered['Yield'].mean():.2f}",
                          f"{len(filtered):,} records", "accent"), unsafe_allow_html=True)
        k[1].markdown(kpi("Average rainfall", f"{filtered['Annual_Rainfall'].mean():,.0f}",
                          "Annual", "teal"), unsafe_allow_html=True)
        k[2].markdown(kpi("Average temperature", f"{filtered['Avg_Temperature'].mean():.1f}",
                          "Per record"), unsafe_allow_html=True)
        k[3].markdown(kpi("Total cultivated area", f"{filtered['Area'].sum():,.0f}",
                          f"{filtered['Crop'].nunique()} crops", "gold"), unsafe_allow_html=True)
        st.write("")

        tab1, tab2, tab3, tab4 = st.tabs(["Performance", "Trends", "Relationships", "Data"])

        # ---------- Performance ----------
        with tab1:
            left, right = st.columns(2)
            with left:
                with st.container(border=True):
                    section_title("Crop performance", "Top 15 crops by average yield.")
                    crop_data = (
                        filtered.groupby("Crop", as_index=False)["Yield"].mean()
                        .sort_values("Yield", ascending=False).head(15)
                        .sort_values("Yield")
                    )
                    fig = px.bar(crop_data, x="Yield", y="Crop", orientation="h",
                                 color="Yield", color_continuous_scale=BLUE_SCALE)
                    fig.update_layout(coloraxis_showscale=False)
                    show_chart(fig, 460, key="ca_top_crops")
            with right:
                with st.container(border=True):
                    section_title("Area share by crop", "Top 10 crops by cultivated area.")
                    area_crop = (
                        filtered.groupby("Crop", as_index=False)["Area"].sum()
                        .sort_values("Area", ascending=False).head(10)
                    )
                    fig = px.pie(area_crop, names="Crop", values="Area", hole=0.55,
                                 color_discrete_sequence=CHART_COLORS)
                    fig.update_traces(textinfo="percent")
                    show_chart(fig, 460, key="ca_area_pie")

            left, right = st.columns(2)
            with left:
                with st.container(border=True):
                    section_title("Seasonal performance", "Average yield by season.")
                    s = (filtered.groupby("Season", as_index=False)["Yield"].mean()
                         .sort_values("Yield", ascending=False))
                    fig = px.bar(s, x="Season", y="Yield", color="Season",
                                 color_discrete_sequence=CHART_COLORS, text_auto=".2f")
                    fig.update_layout(showlegend=False)
                    show_chart(fig, 360, key="ca_season_bar")
            with right:
                with st.container(border=True):
                    section_title("Yield spread, top crops", "Distribution for the 8 most-recorded crops.")
                    top8 = filtered["Crop"].value_counts().head(8).index
                    fig = px.box(clip_top(filtered[filtered["Crop"].isin(top8)]),
                                 x="Crop", y="Yield", color="Crop",
                                 color_discrete_sequence=CHART_COLORS)
                    fig.update_layout(showlegend=False)
                    fig.update_xaxes(tickangle=-30)
                    show_chart(fig, 360, key="ca_box")

        # ---------- Trends ----------
        with tab2:
            with st.container(border=True):
                crops_here = sorted(filtered["Crop"].unique())
                pick = st.selectbox("Choose a crop", crops_here, key="trend_crop")
                one = filtered[filtered["Crop"] == pick]
                yr = one.groupby("Crop_Year", as_index=False).agg(
                    Yield=("Yield", "mean"), Area=("Area", "sum"))
                fig = make_subplots(specs=[[{"secondary_y": True}]])
                fig.add_trace(go.Bar(x=yr["Crop_Year"], y=yr["Area"], name="Area",
                                     marker_color="#D6E0FB"), secondary_y=False)
                fig.add_trace(go.Scatter(x=yr["Crop_Year"], y=yr["Yield"], name="Avg yield",
                                         mode="lines+markers",
                                         line=dict(color=PRIMARY, width=3)), secondary_y=True)
                fig.update_layout(title=f"{pick}: yield and area by year")
                fig.update_yaxes(title_text="Area", secondary_y=False)
                fig.update_yaxes(title_text="Yield", secondary_y=True, showgrid=False)
                show_chart(fig, 400, key="ca_trend_one")

            left, right = st.columns(2)
            with left:
                with st.container(border=True):
                    section_title("Leading crops over time", "Average yield of the 5 most-recorded crops.")
                    top5 = filtered["Crop"].value_counts().head(5).index
                    t5 = (filtered[filtered["Crop"].isin(top5)]
                          .groupby(["Crop_Year", "Crop"], as_index=False)["Yield"].mean())
                    fig = px.line(t5, x="Crop_Year", y="Yield", color="Crop",
                                  color_discrete_sequence=CHART_COLORS)
                    show_chart(fig, 380, key="ca_top5_lines")
            with right:
                with st.container(border=True):
                    section_title("Season mix over time", "Records per season each year.")
                    mix = (filtered.groupby(["Crop_Year", "Season"], as_index=False)
                           .size().rename(columns={"size": "Records"}))
                    fig = px.area(mix, x="Crop_Year", y="Records", color="Season",
                                  color_discrete_sequence=CHART_COLORS)
                    show_chart(fig, 380, key="ca_season_mix")

        # ---------- Relationships ----------
        with tab3:
            sample = filtered[filtered["Yield"] > 0].sample(
                n=min(2000, len(filtered[filtered["Yield"] > 0])), random_state=42
            ) if (filtered["Yield"] > 0).any() else filtered

            left, right = st.columns(2)
            with left:
                with st.container(border=True):
                    section_title("Rainfall vs yield", "Sample of up to 2,000 records, log scale on yield.")
                    fig = px.scatter(sample, x="Annual_Rainfall", y="Yield", color="Season",
                                     hover_data=["Crop", "State"], opacity=0.65, log_y=True,
                                     color_discrete_sequence=CHART_COLORS)
                    fig.update_traces(marker=dict(size=7))
                    show_chart(fig, 400, key="ca_rain_scatter")
            with right:
                with st.container(border=True):
                    section_title("Temperature vs yield", "Same sample, coloured by season.")
                    fig = px.scatter(sample, x="Avg_Temperature", y="Yield", color="Season",
                                     hover_data=["Crop", "State"], opacity=0.65, log_y=True,
                                     color_discrete_sequence=CHART_COLORS)
                    fig.update_traces(marker=dict(size=7))
                    show_chart(fig, 400, key="ca_temp_scatter")

            left, right = st.columns(2)
            with left:
                with st.container(border=True):
                    section_title("Area vs yield", "Do larger plantings yield more or less?")
                    fig = px.scatter(sample, x="Area", y="Yield", color="Season",
                                     hover_data=["Crop", "State"], opacity=0.65,
                                     log_x=True, log_y=True,
                                     color_discrete_sequence=CHART_COLORS)
                    fig.update_traces(marker=dict(size=7))
                    show_chart(fig, 400, key="ca_area_scatter")
            with right:
                with st.container(border=True):
                    section_title("Correlation matrix", "Pearson correlation between numeric fields.")
                    corr = filtered[["Crop_Year", "Area", "Annual_Rainfall",
                                     "Avg_Temperature", "Yield"]].corr()
                    fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1,
                                    color_continuous_scale=DIVERGING, aspect="auto")
                    show_chart(fig, 400, key="ca_corr")

        # ---------- Data ----------
        with tab4:
            with st.container(border=True):
                section_title("Dataset preview", "First 200 records after filters.")
                st.dataframe(filtered.head(200), use_container_width=True, hide_index=True)
                st.download_button(
                    "Download filtered data (CSV)",
                    filtered.to_csv(index=False).encode("utf-8"),
                    file_name="cropwise_filtered.csv",
                    mime="text/csv",
                )

# =====================================================
# 9. STATE INSIGHTS
# =====================================================

elif page == "State Insights":

    page_header(
        "State Insights",
        "Compare regional yield, rainfall, crop mix and seasons across states.",
    )

    state_summary = (
        df.groupby("State", as_index=False)
        .agg(
            Average_Yield=("Yield", "mean"),
            Average_Rainfall=("Annual_Rainfall", "mean"),
            Average_Temperature=("Avg_Temperature", "mean"),
            Total_Area=("Area", "sum"),
            Crop_Count=("Crop", "nunique"),
            Records=("Yield", "count"),
        )
        .sort_values("Average_Yield", ascending=False)
    )

    k = st.columns(4)
    k[0].markdown(kpi("States analysed", f"{df['State'].nunique():,}", "", "accent"), unsafe_allow_html=True)
    k[1].markdown(kpi("Average yield", f"{df['Yield'].mean():.2f}", "All states", "gold"), unsafe_allow_html=True)
    k[2].markdown(kpi("Average rainfall", f"{df['Annual_Rainfall'].mean():,.0f}", "All states", "teal"), unsafe_allow_html=True)
    k[3].markdown(kpi("Crop records", f"{len(df):,}", ""), unsafe_allow_html=True)
    st.write("")

    all_states = sorted(df["State"].dropna().unique())
    default_states = (
        state_summary.sort_values("Records", ascending=False)["State"].head(8).tolist()
    )
    selected_states = st.multiselect("States to compare", options=all_states, default=default_states)

    if not selected_states:
        st.info("Select at least one state to see regional insights.")
    else:
        sf = state_summary[state_summary["State"].isin(selected_states)].copy()
        sr = df[df["State"].isin(selected_states)].copy()

        tab1, tab2, tab3, tab4 = st.tabs(["Ranking", "Crop mix", "Seasons", "Summary table"])

        # ---------- Ranking ----------
        with tab1:
            left, right = st.columns(2)
            with left:
                with st.container(border=True):
                    section_title("Yield ranking", "Average yield by state.")
                    fig = px.bar(sf.sort_values("Average_Yield"), x="Average_Yield", y="State",
                                 orientation="h", color="Average_Yield",
                                 color_continuous_scale=BLUE_SCALE,
                                 labels={"Average_Yield": "Average yield"})
                    fig.update_layout(coloraxis_showscale=False)
                    show_chart(fig, 430, key="si_rank")
            with right:
                with st.container(border=True):
                    section_title("Rainfall comparison", "Average annual rainfall by state.")
                    fig = px.bar(sf.sort_values("Average_Rainfall", ascending=False),
                                 x="State", y="Average_Rainfall", color="Average_Rainfall",
                                 color_continuous_scale=WARM_SCALE,
                                 labels={"Average_Rainfall": "Average rainfall"})
                    fig.update_layout(coloraxis_showscale=False)
                    fig.update_xaxes(tickangle=-35)
                    show_chart(fig, 430, key="si_rain")

            left, right = st.columns(2)
            with left:
                with st.container(border=True):
                    section_title("Rainfall vs yield by state",
                                  "Bubble size is total cultivated area.")
                    fig = px.scatter(sf, x="Average_Rainfall", y="Average_Yield",
                                     size="Total_Area", color="State", hover_name="State",
                                     size_max=55, color_discrete_sequence=CHART_COLORS,
                                     labels={"Average_Rainfall": "Average rainfall",
                                             "Average_Yield": "Average yield"})
                    show_chart(fig, 420, key="si_bubble")
            with right:
                with st.container(border=True):
                    section_title("Area share", "Total cultivated area by state.")
                    fig = px.treemap(sf, path=["State"], values="Total_Area",
                                     color="Average_Yield", color_continuous_scale=BLUE_SCALE)
                    fig.update_traces(textinfo="label+percent root")
                    show_chart(fig, 420, key="si_tree")

            with st.container(border=True):
                section_title("Yield trend by state", "Average yield per year for the selected states.")
                trend = sr.groupby(["Crop_Year", "State"], as_index=False)["Yield"].mean()
                fig = px.line(trend, x="Crop_Year", y="Yield", color="State",
                              color_discrete_sequence=CHART_COLORS)
                show_chart(fig, 400, key="si_trend")

        # ---------- Crop mix ----------
        with tab2:
            crop_state = sr.groupby(["State", "Crop"], as_index=False)["Yield"].mean()
            top_crops = (crop_state.groupby("Crop")["Yield"].mean()
                         .sort_values(ascending=False).head(10).index)
            crop_state_top = crop_state[crop_state["Crop"].isin(top_crops)]

            with st.container(border=True):
                section_title("Top 10 crops across states", "Average yield, grouped by state.")
                fig = px.bar(crop_state_top, x="Crop", y="Yield", color="State",
                             barmode="group", color_discrete_sequence=CHART_COLORS)
                fig.update_xaxes(tickangle=-30)
                show_chart(fig, 440, key="si_group")

            left, right = st.columns(2)
            with left:
                with st.container(border=True):
                    section_title("Crop vs state heatmap", "Colour shows average yield.")
                    heat = crop_state_top.pivot(index="Crop", columns="State", values="Yield")
                    fig = px.imshow(heat, color_continuous_scale=BLUE_SCALE, aspect="auto",
                                    labels={"color": "Average yield"})
                    show_chart(fig, 440, key="si_heat")
            with right:
                with st.container(border=True):
                    section_title("Crop diversity", "Number of distinct crops per state.")
                    fig = px.bar(sf.sort_values("Crop_Count"), x="Crop_Count", y="State",
                                 orientation="h", color_discrete_sequence=[TEAL],
                                 labels={"Crop_Count": "Unique crops"})
                    show_chart(fig, 440, key="si_div")

        # ---------- Seasons ----------
        with tab3:
            left, right = st.columns(2)
            with left:
                with st.container(border=True):
                    section_title("Season by state", "Average yield for each season.")
                    ss = sr.groupby(["State", "Season"], as_index=False)["Yield"].mean()
                    fig = px.bar(ss, x="State", y="Yield", color="Season", barmode="group",
                                 color_discrete_sequence=CHART_COLORS)
                    fig.update_xaxes(tickangle=-30)
                    show_chart(fig, 420, key="si_season_bar")
            with right:
                with st.container(border=True):
                    section_title("Season heatmap", "Colour shows average yield.")
                    pv = ss.pivot(index="State", columns="Season", values="Yield")
                    fig = px.imshow(pv, text_auto=".1f", color_continuous_scale=WARM_SCALE,
                                    aspect="auto", labels={"color": "Average yield"})
                    show_chart(fig, 420, key="si_season_heat")

            with st.container(border=True):
                section_title("Season mix by state", "Share of records in each season.")
                mix = sr.groupby(["State", "Season"], as_index=False).size()
                mix = mix.rename(columns={"size": "Records"})
                fig = px.bar(mix, x="State", y="Records", color="Season",
                             barmode="relative", color_discrete_sequence=CHART_COLORS)
                fig.update_layout(barnorm="percent", yaxis_title="Share of records (%)")
                fig.update_xaxes(tickangle=-30)
                show_chart(fig, 400, key="si_season_mix")

        # ---------- Summary table ----------
        with tab4:
            with st.container(border=True):
                section_title("State performance summary")
                table = sf.copy()
                table.columns = ["State", "Average yield", "Average rainfall",
                                 "Average temperature", "Total area", "Unique crops", "Records"]
                st.dataframe(table.round(2), use_container_width=True, hide_index=True)
                st.download_button(
                    "Download summary (CSV)",
                    table.round(2).to_csv(index=False).encode("utf-8"),
                    file_name="state_summary.csv",
                    mime="text/csv",
                )

# =====================================================
# 10. ABOUT
# =====================================================

elif page == "About":

    page_header(
        "About CropWise AI",
        "Project overview, technology and machine learning approach.",
    )

    callout(
        "My Farm – CropWise AI",
        "A data analytics and machine learning platform for studying crop yield patterns "
        "and generating analytical yield estimates.",
    )

    section_title("Project overview")
    st.write(
        "CropWise AI is a final-year data analytics and machine learning project focused on "
        "historical agricultural data. It combines exploratory analysis, interactive "
        "visualisations and a trained Random Forest regression model."
    )

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("### Agricultural analysis")
            st.write("Analyse yield, cultivated area, rainfall, temperature and seasonal patterns.")
    with c2:
        with st.container(border=True):
            st.markdown("### Machine learning")
            st.write("Estimate crop yield with the trained Random Forest regression model.")

    st.write("")
    section_title("Technology stack")
    tech = [
        ("Python", "Programming and analytical processing"),
        ("Pandas", "Data cleaning and manipulation"),
        ("Scikit-learn", "Machine learning model development"),
        ("Random Forest", "Regression-based yield estimation"),
        ("Streamlit", "Interactive dashboard development"),
        ("Plotly", "Interactive charts and visualisations"),
        ("SQL", "Data querying and analysis"),
        ("Power BI", "Business intelligence reporting"),
    ]
    for i in range(0, len(tech), 4):
        cols = st.columns(4)
        for col, (name, desc) in zip(cols, tech[i:i + 4]):
            with col:
                with st.container(border=True):
                    st.markdown(f"**{name}**")
                    st.caption(desc)

    st.write("")
    section_title("Model inputs", "The seven features used by the model.")
    features = ["Crop", "State", "Season", "Crop year", "Area", "Annual rainfall", "Average temperature"]
    cols = st.columns(4)
    for i, f in enumerate(features):
        cols[i % 4].markdown(f"• {f}")

    st.write("")
    section_title("Dataset information")
    d = st.columns(3)
    d[0].markdown(kpi("Data records", f"{len(df):,}", "", "accent"), unsafe_allow_html=True)
    d[1].markdown(kpi("Unique crops", f"{df['Crop'].nunique():,}", ""), unsafe_allow_html=True)
    d[2].markdown(kpi("States", f"{df['State'].nunique():,}", "", "gold"), unsafe_allow_html=True)

    st.write("")
    st.warning(
        "Predictions are analytical estimates based on historical data. They are not "
        "guaranteed outcomes, profitability advice or a replacement for local expert guidance."
    )

footer()
