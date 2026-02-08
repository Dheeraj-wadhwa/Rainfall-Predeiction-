# Rainfall Prediction System 🌧️

A simple machine learning project to predict if it will rain tomorrow based on historical weather data.

## 🚀 Features
- **Data Collection**: Fetches historical weather data automatically.
- **Data Analysis**: Visualizes weather trends and correlations.
- **Prediction Model**: Uses Random Forest (94% accuracy) to predict rainfall.
- **Web App**: Easy-to-use interface built with Streamlit.

## 🛠️ Installation

1. **Clone the repository** (or download the files).
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## ▶️ How to Run

1. **Collect Data**:
   ```bash
   python src/data_collector.py
   ```
2. **Process Data**:
   ```bash
   python src/preprocessor.py
   ```
3. **Train Model**:
   ```bash
   python src/train_model.py
   ```
4. **Run the App**:
   ```bash
   streamlit run app.py
   ```

## 📂 Project Structure
- `data/`: Raw and processed weather data.
- `models/`: Saved ML models.
- `src/`: Python scripts for data and training.
- `reports/`: EDA reports and model performance.
- `app.py`: The web application.

---
Built with Python, Scikit-Learn, and Streamlit.
