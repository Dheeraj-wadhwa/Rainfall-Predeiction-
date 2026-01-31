import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime

# Load models and scaler
MODEL_PATH = os.path.join("models", "best_model.pkl")
SCALER_PATH = os.path.join("models", "scaler.pkl")

@st.cache_resource
def load_resources():
    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        return model, scaler
    except Exception as e:
        st.error(f"Error loading model/scaler: {e}")
        return None, None

model, scaler = load_resources()

feature_names = [
    'temperature_2m_max', 'temperature_2m_min', 'temperature_2m_mean',
    'precipitation_sum', 'rain_sum', 'wind_speed_10m_max', 
    'pressure_msl_mean', 'relative_humidity_2m_mean',
    'month', 'day_of_year',
    'rolling_3d_temperature_2m_max', 'rolling_3d_temperature_2m_min', 'rolling_3d_rain_sum'
]

def main():
    st.set_page_config(page_title="Rainfall Prediction System", layout="centered")
    
    st.title("🌧️ Rainfall Prediction System")
    st.markdown("Predict if it will rain tomorrow based on weather parameters.")
    
    if model is None or scaler is None:
        st.warning("Model not found. Please train the model first.")
        return

    with st.form("prediction_form"):
        st.subheader("Enter Weather Details for Today")
        
        col1, col2 = st.columns(2)
        
        with col1:
            temp_max = st.number_input("Max Temperature (°C)", value=30.0)
            temp_min = st.number_input("Min Temperature (°C)", value=25.0)
            temp_mean = st.number_input("Mean Temperature (°C)", value=28.0)
            precip_sum = st.number_input("Precipitation Sum (mm)", value=0.0)
            rain_sum = st.number_input("Rain Sum (mm)", value=0.0)
        
        with col2:
            wind_speed = st.number_input("Max Wind Speed (km/h)", value=15.0)
            pressure = st.number_input("Pressure (hPa)", value=1010.0)
            humidity = st.number_input("Humidity (%)", value=60.0)
        
        st.subheader("Derived Features (Auto-calculated)")
        # Ideally, rolling features require history. For this demo, we can approximation or ask user.
        # We will approximate rolling as current values for simplicity in this demo form,
        # or add inputs for them. Let's add inputs for better accuracy if user knows.
        
        st.info("For rolling averages, we'll use current values as approximation if history is unknown.")
        
        rolling_temp_max = temp_max # Approximation
        rolling_temp_min = temp_min
        rolling_rain_sum = rain_sum
        
        submitted = st.form_submit_button("Predict Rainfall")
        
    if submitted:
        # Prepare input vector
        today = datetime.now()
        month = today.month
        day_of_year = today.timetuple().tm_yday
        
        input_data = pd.DataFrame([{
            'temperature_2m_max': temp_max,
            'temperature_2m_min': temp_min,
            'temperature_2m_mean': temp_mean,
            'precipitation_sum': precip_sum,
            'rain_sum': rain_sum,
            'wind_speed_10m_max': wind_speed,
            'pressure_msl_mean': pressure,
            'relative_humidity_2m_mean': humidity,
            'month': month,
            'day_of_year': day_of_year,
            'rolling_3d_temperature_2m_max': rolling_temp_max,
            'rolling_3d_temperature_2m_min': rolling_temp_min,
            'rolling_3d_rain_sum': rolling_rain_sum
        }])
        
        # Scale input
        try:
            input_scaled = scaler.transform(input_data)
            
            # Predict
            prediction = model.predict(input_scaled)[0]
            probability = model.predict_proba(input_scaled)[0][1]
            
            st.divider()
            if prediction == 1:
                st.success(f"### ☔ Yes, it is expected to rain tomorrow! (Probability: {probability:.2%})")
            else:
                st.balloons()
                st.info(f"### ☀️ No rain expected tomorrow. (Probability of rain: {probability:.2%})")
                
        except Exception as e:
            st.error(f"Prediction Error: {e}")

if __name__ == "__main__":
    main()
