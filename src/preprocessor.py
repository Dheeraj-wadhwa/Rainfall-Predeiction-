import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

INPUT_FILE = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "weather_data.csv")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")

def preprocess_data():
    if not os.path.exists(INPUT_FILE):
        print(f"File not found: {INPUT_FILE}")
        return

    print("Loading data...")
    df = pd.read_csv(INPUT_FILE)
    
    # 1. Date conversion
    df['time'] = pd.to_datetime(df['time'])
    df = df.sort_values('time')
    
    # 2. Handle missing values
    # Forward fill is appropriate for weather data
    df = df.fillna(method='ffill')
    df = df.fillna(method='bfill') # For any leading NaNs
    
    # 3. Feature Engineering
    # Extract date features
    df['month'] = df['time'].dt.month
    df['day_of_year'] = df['time'].dt.dayofyear
    
    # Target: Predict Rain Tomorrow
    # Shift rain_sum to create target variable aligned with today's weather
    # Target = Rain occurred tomorrow? (1 if > 0.2mm else 0)
    df['rain_tomorrow_amount'] = df['rain_sum'].shift(-1)
    df['target_rain_tomorrow'] = (df['rain_tomorrow_amount'] > 0.2).astype(int) # Threshold for "Rain"
    
    # Drop the last row as it has no target
    df = df.dropna()
    
    # Rolling averages (past 3 days)
    cols_to_roll = ['temperature_2m_max', 'temperature_2m_min', 'rain_sum']
    for col in cols_to_roll:
        df[f'rolling_3d_{col}'] = df[col].rolling(window=3).mean()
        
    df = df.dropna() # Drop rows with NaNs from rolling
    
    # 4. Select Features
    features = [
        'temperature_2m_max', 'temperature_2m_min', 'temperature_2m_mean',
        'precipitation_sum', 'rain_sum', 'wind_speed_10m_max', 
        'pressure_msl_mean', 'relative_humidity_2m_mean',
        'month', 'day_of_year',
        'rolling_3d_temperature_2m_max', 'rolling_3d_temperature_2m_min', 'rolling_3d_rain_sum'
    ]
    
    # Target
    target = 'target_rain_tomorrow'
    
    X = df[features]
    y = df[target]
    
    # 5. Split Data
    # Used shuffle=False for time series data splitting usually, but for general rainfall prediction 
    # random split is often accepted if seasonality is handled. 
    # However, to be strict with time series, we should split by time.
    # Let's use simple random split for this demo effectively, or time-based.
    # Time-based:
    train_size = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
    y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]
    
    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save processed data
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Convert back to DF to save with headers
    X_train_df = pd.DataFrame(X_train_scaled, columns=features)
    X_test_df = pd.DataFrame(X_test_scaled, columns=features)
    
    X_train_df['target'] = y_train.values
    X_test_df['target'] = y_test.values
    
    X_train_df.to_csv(os.path.join(OUTPUT_DIR, "train.csv"), index=False)
    X_test_df.to_csv(os.path.join(OUTPUT_DIR, "test.csv"), index=False)
    
    # Save scaler for later use (deployment)
    import joblib
    models_dir = os.path.join(os.path.dirname(__file__), "..", "models")
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(scaler, os.path.join(models_dir, "scaler.pkl"))
    
    print(f"Data processed and saved to {OUTPUT_DIR}")
    print(f"Train shape: {X_train_df.shape}, Test shape: {X_test_df.shape}")
    print(f"Class balance (Train): {y_train.value_counts(normalize=True).to_dict()}")

if __name__ == "__main__":
    preprocess_data()
