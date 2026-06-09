import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib


def load_data(path=None):
    # Try explicit path, otherwise look for common files in ./data
    if path:
        p = path
    else:
        candidates = ["data/rainfall_data.xlsx", "data/rainfall_data.csv", "data/sample_data.csv"]
        p = next((c for c in candidates if os.path.exists(c)), None)

    if not p:
        raise FileNotFoundError("No dataset found. Put a CSV/XLSX at data/rainfall_data.csv or data/rainfall_data.xlsx")

    if p.lower().endswith('.xlsx'):
        df = pd.read_excel(p, engine='openpyxl')
    else:
        df = pd.read_csv(p, encoding='latin1', on_bad_lines='skip')

    return df


def ensure_dirs():
    os.makedirs('models', exist_ok=True)
    os.makedirs('outputs', exist_ok=True)


def main(data_path=None):
    ensure_dirs()

    print('\n--- Loading Data ---')
    df = load_data(data_path)
    print(df.head())

    print('\n--- Missing Values ---')
    print(df.isnull().sum())

    df = df.dropna()

    # Check required columns
    features = ['Temperature', 'Humidity', 'WindSpeed', 'Pressure']
    target = 'Rainfall'

    missing_cols = [c for c in features + [target] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    # Correlation heatmap
    plt.figure(figsize=(8, 6))
    sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
    plt.title("Correlation Heatmap")
    heatmap_path = os.path.join('outputs', 'correlation_heatmap.png')
    plt.savefig(heatmap_path, bbox_inches='tight')
    plt.close()
    print(f"Saved correlation heatmap to {heatmap_path}")

    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print('\n--- Model Evaluation ---')
    print('R² Score:', r2_score(y_test, y_pred))
    print('RMSE:', np.sqrt(mean_squared_error(y_test, y_pred)))

    # Scatter plot actual vs predicted
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, y_pred, alpha=0.6)
    plt.xlabel('Actual Rainfall')
    plt.ylabel('Predicted Rainfall')
    plt.title('Actual vs Predicted Rainfall')
    scatter_path = os.path.join('outputs', 'actual_vs_predicted.png')
    plt.savefig(scatter_path, bbox_inches='tight')
    plt.close()
    print(f"Saved scatter plot to {scatter_path}")

    model_path = os.path.join('models', 'rf_model.joblib')
    joblib.dump(model, model_path)
    print(f"Saved trained model to {model_path}")

    # Example single prediction using a default sample
    example = pd.DataFrame({
        'Temperature': [28],
        'Humidity': [85],
        'WindSpeed': [12],
        'Pressure': [1010]
    })

    pred = model.predict(example)[0]
    print('\nExample input:', example.to_dict(orient='list'))
    print('Predicted Rainfall (mm):', float(pred))


if __name__ == '__main__':
    ds = None
    if len(sys.argv) > 1:
        ds = sys.argv[1]
    main(ds)
