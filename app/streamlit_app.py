
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Urban Mobility | Demand Predictor",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# 2. CUSTOM CSS
# =====================================================

st.markdown("""
<style>
    .stApp {
        background-color: #F5F7FB;
    }

    .main-title {
        font-size: 34px;
        font-weight: 800;
        color: #17324D;
        margin-bottom: 5px;
    }

    .subtitle {
        color: #64748B;
        font-size: 16px;
        margin-bottom: 25px;
    }

    .section-title {
        color: #17324D;
        font-size: 21px;
        font-weight: 700;
    }

    div[data-testid="stMetric"] {
        background: white;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
    }

    .result-box {
        background: #E8F5EE;
        padding: 22px;
        border-radius: 12px;
        border-left: 5px solid #16865B;
    }

    .footer {
        text-align: center;
        color: #64748B;
        font-size: 13px;
        padding-top: 25px;
    }

    .stButton button {
        background-color: #176B55;
        color: white;
        border-radius: 8px;
        font-weight: 600;
        width: 100%;
        height: 48px;
    }
</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. LOAD TRAINED MODEL
# =====================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "bike_demand_model.pkl"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()


# =====================================================
# 4. SIDEBAR
# =====================================================

with st.sidebar:
    st.title("🚲 Urban Mobility")

    st.write("Hourly Bicycle Demand Prediction")

    st.divider()

    st.subheader("Model Information")

    st.write("**Algorithm:** Random Forest Regressor")
    st.write("**Dataset:** Seoul Bike Sharing")
    st.write("**Training:** Time-based split")

    st.divider()

    st.subheader("Test Performance")

    st.metric("MAE", "216.92 bikes")
    st.metric("RMSE", "316.12")
    st.metric("R² Score", "0.7343")

    st.divider()

    st.caption("Developed as an independent Machine Learning portfolio project.")


# =====================================================
# 5. MAIN HEADER
# =====================================================

st.markdown(
    '<div class="main-title">Urban Mobility Demand Predictor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Predict hourly bicycle rental demand using weather, '
    'time and seasonal information.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# =====================================================
# 6. INPUT FORM
# =====================================================

st.markdown(
    '<div class="section-title">🌤️ Weather & Time Information</div>',
    unsafe_allow_html=True
)

st.write("Enter the conditions for which you want to estimate bicycle demand.")

with st.form("prediction_form"):

    # DATE AND TIME

    st.subheader("📅 Date and Time")

    col1, col2 = st.columns(2)

    with col1:
        selected_date = st.date_input(
            "Select Date",
            value=pd.to_datetime("2018-11-30").date()
        )

    with col2:
        hour = st.slider(
            "Hour of Day",
            min_value=0,
            max_value=23,
            value=8
        )

    st.divider()

    # WEATHER

    st.subheader("🌡️ Weather Conditions")

    col1, col2, col3 = st.columns(3)

    with col1:
        temperature = st.number_input(
            "Temperature (°C)",
            min_value=-30.0,
            max_value=45.0,
            value=15.0,
            step=0.5
        )

        humidity = st.slider(
            "Humidity (%)",
            min_value=0,
            max_value=100,
            value=50
        )

        wind_speed = st.number_input(
            "Wind Speed (m/s)",
            min_value=0.0,
            max_value=20.0,
            value=1.5
        )

    with col2:
        visibility = st.number_input(
            "Visibility (10m)",
            min_value=0,
            max_value=2000,
            value=1500
        )

        dew_point = st.number_input(
            "Dew Point Temperature (°C)",
            min_value=-40.0,
            max_value=40.0,
            value=5.0
        )

        solar_radiation = st.number_input(
            "Solar Radiation (MJ/m2)",
            min_value=0.0,
            max_value=5.0,
            value=0.5
        )

    with col3:
        rainfall = st.number_input(
            "Rainfall (mm)",
            min_value=0.0,
            max_value=100.0,
            value=0.0
        )

        snowfall = st.number_input(
            "Snowfall (cm)",
            min_value=0.0,
            max_value=20.0,
            value=0.0
        )

    st.divider()

    # SEASONAL INFORMATION

    st.subheader("🌿 Seasonal Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        season = st.selectbox(
            "Season",
            ["Spring", "Summer", "Autumn", "Winter"]
        )

    with col2:
        holiday = st.selectbox(
            "Holiday",
            ["No Holiday", "Holiday"]
        )

    with col3:
        functioning_day = st.selectbox(
            "Functioning Day",
            ["Yes", "No"]
        )

    st.divider()

    submitted = st.form_submit_button(
        "🚀 Predict Bike Demand"
    )


# =====================================================
# 7. PREDICTION
# =====================================================

if submitted:

    # Extract date features

    date = pd.Timestamp(selected_date)

    month = date.month
    day = date.day
    year = date.year
    day_of_week = date.dayofweek

    is_weekend = int(day_of_week >= 5)

    # Prepare input in original feature format

    input_data = pd.DataFrame([{
        "Hour": hour,
        "Temperature(°C)": temperature,
        "Humidity(%)": humidity,
        "Wind speed (m/s)": wind_speed,
        "Visibility (10m)": visibility,
        "Dew point temperature(°C)": dew_point,
        "Solar Radiation (MJ/m2)": solar_radiation,
        "Rainfall(mm)": rainfall,
        "Snowfall (cm)": snowfall,
        "Seasons": season,
        "Holiday": holiday,
        "Functioning Day": functioning_day,
        "Year": year,
        "Month": month,
        "Day": day,
        "DayOfWeek": day_of_week,
        "IsWeekend": is_weekend
    }])

    # Predict

    try:
        raw_prediction = float(model.predict(input_data)[0])

        # Bike demand cannot be negative
        prediction = max(0, int(round(raw_prediction)))

        st.divider()

        st.subheader("📊 Prediction Results")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown(
                f"""
                <div class="result-box">
                    <h4>Estimated Hourly Demand</h4>
                    <h1 style="color:#176B55;">
                        {prediction:,}
                    </h1>
                    <p>Expected bicycle rentals</p>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col2:
            st.metric(
                "Prediction Time",
                f"{hour:02d}:00"
            )

            st.metric(
                "Selected Date",
                date.strftime("%d %B %Y")
            )

            st.metric(
                "Season",
                season
            )

        st.divider()

        st.subheader("📈 Demand Visualization")

        chart_data = pd.DataFrame({
            "Category": ["Predicted Bike Demand"],
            "Bicycle Rentals": [prediction]
        }).set_index("Category")

        st.bar_chart(
            chart_data,
            color="#16865B"
        )

        st.caption(
            "The chart represents the model's estimated "
            "hourly bicycle rental demand."
        )

        if functioning_day == "No":
            st.info(
                "The selected day is marked as a non-functioning day. "
                "Interpret the prediction in that context."
            )

        if raw_prediction < 0:
            st.caption(
                f"Raw model output: {raw_prediction:.2f}. "
                "The displayed estimate is clipped to zero "
                "because negative rentals are not possible."
            )

        st.success("Prediction generated successfully!")

    except Exception as e:
        st.error(f"Prediction failed: {e}")


# =====================================================
# 8. FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div class="footer">
        Urban Mobility Demand Predictor |
        Machine Learning Portfolio Project<br>
        Model trained on Seoul Bike Sharing Demand dataset.
        Predictions are estimates, not guaranteed rental counts.
    </div>
    """,
    unsafe_allow_html=True
)
