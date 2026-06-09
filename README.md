# Rainfall Prediction (Simple)

This small project trains a Random Forest regressor to predict rainfall from basic weather features.

Quick start

1. Create a Python virtual environment and activate it:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Place your dataset in `data/rainfall_data.csv` or `data/rainfall_data.xlsx` (columns: `Temperature,Humidity,WindSpeed,Pressure,Rainfall`). A small sample is included at `data/sample_data.csv`.

4. Run the training script:

```powershell
python src\train_predict.py
```

Optional: pass a custom data path:

```powershell
python src\train_predict.py data\my_data.csv
```

Outputs

- Trained model: `models/rf_model.joblib`
- Plots: `outputs/correlation_heatmap.png`, `outputs/actual_vs_predicted.png`
