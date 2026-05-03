import pandas as pd
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
import time
import joblib
import uvicorn
import os

app = FastAPI()

# 1. Chargement des composants
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model = joblib.load(os.path.join(BASE_DIR, "models/xgboost_final.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "models/scaler_final.pkl"))
imputer = joblib.load(os.path.join(BASE_DIR, "models/imputer_final.pkl"))

true_65_features = imputer.feature_names_in_.tolist()

print(f"✅ Diagnostic : Le modèle attend 65 features. L'API va s'y conformer.")

class Customer(BaseModel):
    tenure: float
    MonthlyCharges: float
    TotalCharges: float
    Contract: int
    InternetService: int
    PaymentMethod: int
    PhoneService: int
    MultipleLines: int
    OnlineSecurity: int
    OnlineBackup: int
    DeviceProtection: int
    TechSupport: int
    StreamingTV: int
    StreamingMovies: int
    gender: int
    SeniorCitizen: int
    Partner: int
    Dependents: int
    PaperlessBilling: int


REQUESTS = Counter('http_requests_total', 'Total HTTP requests', ['method', 'endpoint'])
PREDICTIONS = Counter('predictions_total', 'Total predictions made')
LATENCY = Histogram('prediction_latency_seconds', 'Prediction latency')
ERRORS = Counter('errors_total', 'Total errors', ['error_type'])

@app.middleware("http")
async def add_metrics(request, call_next):
    REQUESTS.labels(method=request.method, endpoint=request.url.path).inc()
    start = time.time()
    response = await call_next(request)
    duration = time.time() - start
    LATENCY.observe(duration)

@app.post("/predict")
def predict(c: Customer):
    df = pd.DataFrame([c.dict()])
    
    # 2. Feature Engineering (On calcule tout pour être sûr de rien rater)
    df['SpendPerMonth'] = df['TotalCharges'] / (df['tenure'] + 1)
    
    service_cols = ['PhoneService', 'MultipleLines', 'InternetService', 
                    'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 
                    'TechSupport', 'StreamingTV', 'StreamingMovies']
    df['NumServices'] = df[service_cols].sum(axis=1)
    
    df['Contract_Charges'] = df['Contract'] * df['MonthlyCharges']
    
    df['Business_Risk_Score'] = (
        (df['Contract'] == 0).astype(int) * 0.4 +
        (df['MonthlyCharges'] > 70).astype(int) * 0.3 +
        (df['tenure'] < 12).astype(int) * 0.2
    )
    
    df['RFM_Segment'] = 2
    df['Tenure_Category'] = 2

    X_final = pd.DataFrame(index=[0])
    
    for col in true_65_features:
        if col in df.columns:
            X_final[col] = df[col]
        else:
            X_final[col] = 0
            
    X_final = X_final[true_65_features]

    X_imputed = imputer.transform(X_final)
    X_scaled = scaler.transform(X_imputed)
    
    proba = model.predict_proba(X_scaled)[0, 1]
    
    return {
        "status": "success",
        "churn_probability": round(float(proba), 4),
        "risk_level": "High" if proba > 0.5 else "Low"
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)