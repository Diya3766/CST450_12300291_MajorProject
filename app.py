import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="My Farm – CropWise AI",
    page_icon="🌾",
    layout="wide"
)

# -----------------------------
# LOAD DATA
# -----------------------------
@st.cache_resource
def load_model():
    return joblib.load("Crop_Yield_Random_Forest_Model.pkl")

@st.cache_data
def load_data():
    return pd.read_csv("Crop_Yield_Cleaned.csv")

model = load_model()
df = load_data()

# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.title("🌾 My Farm")
st.sidebar.caption("CropWise AI")

page = st.sidebar.radio(
    "Navigate",
    [
        "🏠 Farm Overview",
        "🤖 Yield Prediction",
        "📊 Crop Analytics",
        "ℹ️ About Project"
    ]
)

# -----------------------------
# FARM OVERVIEW
# -----------------------------
if page == "🏠 Farm Overview":

    st.title("🌾 My Farm – CropWise AI")
    st.subheader("Smart Crop Yield & Farmer Decision Support")

    st.markdown(
        """
        Welcome to **My Farm – CropWise AI**, a data-driven platform
        designed to analyze historical agricultural data and predict
        crop yield using Machine Learning.
        """
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("🌱 Total Records", f"{len(df):,}")
    col2.metric("🌾 Crops", df["Crop"].nunique())
    col3.metric("📍 States", df["State"].nunique())
    col4.metric("🌦️ Avg Rainfall", f"{df['Annual_Rainfall'].mean():,.0f}")

    st.divider()

    st.subheader("🌾 Crop Yield Overview")

    crop_yield = (
        df.groupby("Crop", as_index=False)["Yield"]
        .mean()
        .sort_values("Yield", ascending=False)
        .head(15)
    )

    fig = px.bar(
        crop_yield,
        x="Yield",
        y="Crop",
        orientation="h",
        title="Top Crops by Historical Average Yield"
    )

    st.plotly_chart(fig, use_container_width=True)

# -----------------------------
# YIELD PREDICTION
# -----------------------------
elif page == "🤖 Yield Prediction":

    st.title("🤖 AI Crop Yield Prediction")

    st.write(
        "Enter farm conditions below to generate a machine-learning-based "
        "yield estimate."
    )

    col1, col2 = st.columns(2)

    with col1:
        crop = st.selectbox(
            "🌾 Crop",
            sorted(df["Crop"].dropna().unique())
        )

        state = st.selectbox(
            "📍 State",
            sorted(df["State"].dropna().unique())
        )

        season = st.selectbox(
            "🌦️ Season",
            sorted(df["Season"].dropna().unique())
        )

        year = st.number_input(
            "📅 Crop Year",
            min_value=int(df["Crop_Year"].min()),
            max_value=int(df["Crop_Year"].max()),
            value=int(df["Crop_Year"].max())
        )

    with col2:

        area = st.number_input(
            "🌱 Area",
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

    if st.button("🔮 Predict Crop Yield", use_container_width=True):

        input_data = pd.DataFrame({
            "Crop": [crop],
            "State": [state],
            "Season": [season],
            "Crop_Year": [year],
            "Area": [area],
            "Annual_Rainfall": [rainfall],
            "Avg_Temperature": [temperature]
        })

        prediction = model.predict(input_data)[0]

        st.success("Prediction generated successfully!")

        st.metric(
            "🌾 Predicted Yield",
            f"{prediction:.2f}"
        )

        st.info(
            "This prediction is based on historical data and the trained "
            "Random Forest model. It should be treated as an analytical "
            "estimate, not a guaranteed agricultural outcome."
        )

# -----------------------------
# CROP ANALYTICS
# -----------------------------
elif page == "📊 Crop Analytics":

    st.title("📊 Crop Analytics")

    selected_state = st.selectbox(
        "Select State",
        ["All States"] + sorted(df["State"].dropna().unique())
    )

    if selected_state != "All States":
        filtered = df[df["State"] == selected_state]
    else:
        filtered = df

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Average Yield",
        f"{filtered['Yield'].mean():.2f}"
    )

    col2.metric(
        "Average Rainfall",
        f"{filtered['Annual_Rainfall'].mean():,.0f}"
    )

    col3.metric(
        "Total Area",
        f"{filtered['Area'].sum():,.0f}"
    )

    st.divider()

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
        title="Average Yield by Crop"
    )

    fig.update_layout(xaxis_tickangle=-45)

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("🌧️ Rainfall vs Yield")

    fig2 = px.scatter(
        filtered.sample(min(2000, len(filtered))),
        x="Annual_Rainfall",
        y="Yield",
        color="Season",
        hover_data=["Crop", "State"]
    )

    st.plotly_chart(fig2, use_container_width=True)

# -----------------------------
# ABOUT
# -----------------------------
else:

    st.title("ℹ️ About My Farm – CropWise AI")

    st.markdown(
        """
        ### 🌾 Project

        **My Farm – CropWise AI** is a final-year data analytics and
        machine learning project focused on crop yield analysis and
        farmer decision support.

        ### 🛠️ Technologies

        - Python
        - Pandas
        - Scikit-learn
        - Random Forest
        - Streamlit
        - Plotly
        - Power BI
        - SQL

        ### 🤖 Machine Learning

        The system uses a **Random Forest Regression** model to estimate
        crop yield using:

        - Crop
        - State
        - Season
        - Crop Year
        - Area
        - Annual Rainfall
        - Average Temperature

        ### ⚠️ Important

        Predictions are analytical estimates based on historical data.
        They should not be treated as guaranteed agricultural advice.
        """
    )

    st.success("🌱 My Farm – CropWise AI is ready!")
