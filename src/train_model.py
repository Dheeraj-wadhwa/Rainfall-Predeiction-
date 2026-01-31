import pandas as pd
import os
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
REPORTS_DIR = os.path.join(os.path.dirname(__file__), "..", "reports")

def train_and_evaluate():
    if not os.path.exists(os.path.join(DATA_DIR, "train.csv")):
        print("Train data not found!")
        return

    print("Loading data...")
    train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    test_df = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    
    X_train = train_df.drop('target', axis=1)
    y_train = train_df['target']
    X_test = test_df.drop('target', axis=1)
    y_test = test_df['target']
    
    models = {
        "Logistic Regression": LogisticRegression(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    }
    
    best_model = None
    best_f1 = 0
    results = []
    
    print("\nTraining models...")
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        print(f"{name} - Accuracy: {acc:.4f}, F1-Score: {f1:.4f}")
        results.append(f"{name} - Accuracy: {acc:.4f}, F1-Score: {f1:.4f}\n")
        results.append(classification_report(y_test, y_pred))
        results.append("\n" + "-"*30 + "\n")
        
        if f1 > best_f1:
            best_f1 = f1
            best_model = model
            best_model_name = name
            
    # Save results
    os.makedirs(REPORTS_DIR, exist_ok=True)
    with open(os.path.join(REPORTS_DIR, "model_performance.txt"), "w") as f:
        f.writelines(results)
        
    # Save best model
    if best_model:
        os.makedirs(MODELS_DIR, exist_ok=True)
        model_path = os.path.join(MODELS_DIR, "best_model.pkl")
        joblib.dump(best_model, model_path)
        print(f"\nBest Model: {best_model_name} (F1: {best_f1:.4f}) saved to {model_path}")

if __name__ == "__main__":
    train_and_evaluate()
