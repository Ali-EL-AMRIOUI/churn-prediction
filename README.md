# Telco Customer Churn Prediction

## Project Overview

This project builds a production-ready machine learning system to predict customer churn for a telecommunications company. The model identifies customers at high risk of leaving, enabling the marketing team to target them with retention offers. The final model saves an estimated 24,150 EUR per year using the optimal decision threshold.

## Dataset

- **Source:** Kaggle Telco Customer Churn
- **Samples:** 7,043 customers
- **Initial features:** 21 columns
- **Churn rate:** 26.54%

## Key Results

| Metric | Value |
|--------|-------|
| AUC-ROC | 0.8451 |
| F1-Score (optimal threshold 0.34) | 0.6204 |
| Accuracy | 80.48% |
| Annual savings | 24,150 EUR |
| Model size | 179 KB |

## Feature Engineering

Created 48 new features (19 → 67 total):

| Category | Features Created |
|----------|------------------|
| Basic | SpendPerMonth, NumServices, Contract_Charges, HighRisk |
| Trend | IsHighSpender, IsLongTenure, HighSpender_LongTenure |
| Ratio | ChargesPerService, TenureGroup |
| Polynomial | MonthlyCharges_squared, Tenure_squared |
| Interaction | Contract_Internet, ElectronicCheck_Risk |
| Behavioral | NoExtraServices, AllServices |
| RFM | Recency_Score, Frequency_Score, Monetary_Score, RFM_Score |
| Business Scores | Business_Risk_Score, Loyalty_Score |

**Most important feature:** Business_Risk_Score (29.5% importance)

## Model Training

### Baseline Models Comparison

| Model | AUC-ROC | F1-Score |
|-------|---------|----------|
| Logistic Regression | 0.8461 | 0.5898 |
| LightGBM | 0.8300 | 0.5602 |
| Random Forest | 0.8199 | 0.5431 |
| XGBoost (default) | 0.8184 | 0.5813 |

### Optuna Tuning - Best XGBoost Parameters

| Parameter | Value |
|-----------|-------|
| n_estimators | 107 |
| max_depth | 3 |
| learning_rate | 0.041 |
| subsample | 0.975 |
| colsample_bytree | 0.997 |
| min_child_weight | 5 |
| gamma | 0.093 |

### Final Model Performance

| Metric | Value |
|--------|-------|
| AUC-ROC | 0.8451 |
| F1-Score (threshold 0.5) | 0.5665 |
| F1-Score (threshold 0.34) | 0.6204 |
| Accuracy | 80.48% |
| Model size | 179 KB |

## Model Evaluation

### Confusion Matrix (threshold 0.5)

| Actual \ Predicted | Non-Churn | Churn |
|-------------------|-----------|-------|
| Non-Churn | 929 | 106 |
| Churn | 169 | 205 |

### Error Analysis

| Error Type | Count | Impact |
|------------|-------|--------|
| False Negatives (undetected churn) | 169 | Lost customers |
| False Positives (false alerts) | 106 | Wasted offers |

### Threshold Optimization

| Threshold | F1-Score | False Negatives | False Positives |
|-----------|----------|-----------------|-----------------|
| 0.5 (default) | 0.5985 | 169 | 106 |
| 0.34 (optimal) | 0.6204 | 110 | 213 |

### Top 10 Most Important Features

| Feature | Importance |
|---------|------------|
| Business_Risk_Score | 29.5% |
| Contract | 6.7% |
| Service_Growth_Rate | 5.7% |
| ElectronicCheck_Risk | 4.1% |
| Service_Density | 3.7% |
| Charges_Per_Service | 3.0% |
| OnlineSecurity | 3.0% |
| Premium_Service_Ratio | 2.9% |
| Interaction_tenure_NumServices | 2.5% |
| ChargesPerService | 2.2% |

## Business Impact

### Cost Assumptions

| Cost Type | Amount |
|-----------|--------|
| Cost per lost customer (False Negative) | 500 EUR |
| Cost per wasted offer (False Positive) | 50 EUR |

### Cost Analysis

| Scenario | Total Cost |
|----------|------------|
| Default threshold (0.5) | 89,800 EUR |
| Optimal threshold (0.34) | 65,650 EUR |
| **Annual savings** | **24,150 EUR** |

## Installation

```bash
git clone https://github.com/Ali-EL-AMRIOUI/churn-prediction.git
cd churn-prediction
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python src/download_data.py
python src/api.py

## Docker Deployment

### Build the image
docker build -t churn-prediction -f deployment/Dockerfile .

### Run the container
docker run -p 8000:8000 churn-prediction

### Or use Docker Compose
docker-compose -f deployment/docker-compose.yml up

### Test the API
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"tenure":12,"MonthlyCharges":85.5,"TotalCharges":1026,"Contract":0,"InternetService":1,"PaymentMethod":2,"PhoneService":1,"MultipleLines":0,"OnlineSecurity":0,"OnlineBackup":0,"DeviceProtection":0,"TechSupport":0,"StreamingTV":0,"StreamingMovies":0,"gender":1,"SeniorCitizen":0,"Partner":0,"Dependents":0,"PaperlessBilling":1}'

### Response Example
{"status":"success","churn_probability":0.6365,"risk_level":"High"}
## Monitoring

### Metrics collected
- Number of requests per endpoint
- Prediction latency
- Total predictions count
- Error count

### Access monitoring tools
| Service | URL |
|---------|-----|
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 (admin/admin) |

### Run with monitoring
```bash
docker-compose -f deployment/docker-compose.yml up

## Project Structure
churn-prediction/
├── data/
│   ├── processed/
│   │   ├── X_features_advanced.csv
│   │   ├── telco_churn_cleaned.csv
│   │   └── y_target.csv
│   ├── raw/
│   └── README.md
├── deployment/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   └── monitoring.yml
├── models/
│   ├── best_params.json
│   ├── confusion_matrix.png
│   ├── confusion_matrix_eval.png
│   ├── feature_importance.png
│   ├── imputer_final.pkl
│   ├── metrics.json
│   ├── optimal_threshold.png
│   ├── pr_curve.png
│   ├── proba_distribution.png
│   ├── roc_pr_curves.png
│   ├── scaler_final.pkl
│   ├── training_columns.pkl
│   └── xgboost_final.pkl
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_training.ipynb
│   └── 04_evaluation.ipynb
├── reports/
├── src/
│   ├── api.py
│   └── download_data.py
├── README.md
└── requirements.txt

## Technologies Used
Data processing: Pandas, NumPy, Scikit-learn
Visualization: Matplotlib, Seaborn
Modeling: XGBoost, Optuna, LightGBM
API: FastAPI, Uvicorn
Deployment: Docker, Docker Compose

## Key Learnings
- Feature engineering matters more than model selection - Business_Risk_Score (29.5% importance) outperformed all raw features
- Default threshold (0.5) is rarely optimal - Threshold 0.34 improved F1-Score by 3.7%
- Business impact calculation convinces stakeholders - 24,150 EUR savings is more persuasive than technical metrics
- Logistic Regression can beat complex models - It achieved the best baseline AUC (0.8461)

## Production Recommendations
- Use threshold = 0.34 for predictions (saves 24,150 EUR/year)
- Monitor False Negatives weekly (500 EUR each)
- Track Business_Risk_Score distribution (29.5% importance)
- Auto-retrain if performance drops >5%

## Author
ALI EL AMRIOUI - https://github.com/Ali-EL-AMRIOUI

## License
MIT License