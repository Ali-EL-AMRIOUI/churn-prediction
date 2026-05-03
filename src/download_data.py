import kagglehub
import pandas as pd
from pathlib import Path

def download_data():
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    
    path = kagglehub.dataset_download("blastchar/telco-customer-churn")
    df = pd.read_csv(f"{path}/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    df.to_csv("data/processed/telco_churn.csv", index=False)
    
    print(f" Téléchargé : {df.shape}")

if __name__ == "__main__":
    download_data()