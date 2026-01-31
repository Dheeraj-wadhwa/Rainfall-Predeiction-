import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

INPUT_FILE = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "weather_data.csv")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "reports", "eda")

def perform_eda():
    if not os.path.exists(INPUT_FILE):
        print(f"File not found: {INPUT_FILE}")
        return

    df = pd.read_csv(INPUT_FILE)
    print("Dataset Info:")
    print(df.info())
    print("\nMissing Values:")
    print(df.isnull().sum())
    print("\nStatistical Summary:")
    print(df.describe())

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Correlation Heatmap
    plt.figure(figsize=(10, 8))
    numeric_df = df.select_dtypes(include=['float64', 'int64'])
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Correlation Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "correlation_heatmap.png"))
    plt.close()
    print("Saved correlation_heatmap.png")

    # 2. Rainfall Distribution
    plt.figure(figsize=(8, 6))
    sns.histplot(df['rain_sum'], bins=50, kde=True)
    plt.title("Rainfall Distribution")
    plt.xlabel("Rain Sum (mm)")
    plt.savefig(os.path.join(OUTPUT_DIR, "rainfall_dist.png"))
    plt.close()
    print("Saved rainfall_dist.png")
    
    # 3. Time Series of Temperature
    if 'time' in df.columns:
        df['time'] = pd.to_datetime(df['time'])
        plt.figure(figsize=(12, 6))
        plt.plot(df['time'], df['temperature_2m_max'], label='Max Temp', alpha=0.7)
        plt.plot(df['time'], df['temperature_2m_min'], label='Min Temp', alpha=0.7)
        plt.title("Temperature Over Time")
        plt.xlabel("Date")
        plt.ylabel("Temperature (°C)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "temp_time_series.png"))
        plt.close()
        print("Saved temp_time_series.png")

if __name__ == "__main__":
    perform_eda()
