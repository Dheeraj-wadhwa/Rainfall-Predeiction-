import requests
import pandas as pd
import os
from datetime import datetime

# Constants for Mumbai, India (can be changed)
LATITUDE = 19.0760
LONGITUDE = 72.8777
START_DATE = "2010-01-01"
END_DATE = datetime.now().strftime("%Y-%m-%d")
API_URL = "https://archive-api.open-meteo.com/v1/archive"

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "weather_data.csv")

def fetch_weather_data():
    """Fetches historical weather data from Open-Meteo API."""
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": "temperature_2m_max,temperature_2m_min,temperature_2m_mean,precipitation_sum,rain_sum,wind_speed_10m_max,pressure_msl_mean,relative_humidity_2m_mean",
        "timezone": "auto"
    }

    print(f"Fetching data from {API_URL}...")
    try:
        response = requests.get(API_URL, params=params)
        response.raise_for_status()
        data = response.json()

        # Parse daily data
        daily_data = data.get("daily", {})
        df = pd.DataFrame(daily_data)
        
        # Ensure output directory exists
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        
        # Save to CSV
        df.to_csv(OUTPUT_FILE, index=False)
        print(f"Data successfully saved to {OUTPUT_FILE}")
        print(f"Shape: {df.shape}")
        print(df.head())

    except Exception as e:
        print(f"Error fetching data: {e}")
        if 'response' in locals():
             print(response.text)

if __name__ == "__main__":
    # Adjust end_date to be safe for archive API (e.g. 5 days ago)
    from datetime import timedelta
    END_DATE = (datetime.now() - timedelta(days=5)).strftime("%Y-%m-%d")
    fetch_weather_data()
