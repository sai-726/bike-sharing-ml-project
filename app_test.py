# Simple FastAPI test - loads models from local MLflow
import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import os
from dotenv import load_dotenv

load_dotenv()

# Configure AWS credentials for S3
os.environ["AWS_ACCESS_KEY_ID"] = os.getenv("AWS_ACCESS_KEY_ID")
os.environ["AWS_SECRET_ACCESS_KEY"] = os.getenv("AWS_SECRET_ACCESS_KEY")
os.environ["AWS_DEFAULT_REGION"] = os.getenv("AWS_REGION", "us-east-1")

app = FastAPI(title="Bike Sharing Prediction API")

# Use local connection to Neon DB (faster than remote EC2)
TRACKING_URI = "postgresql://neondb_owner:npg_qGd5AJIWfy6C@ep-rough-river-adup47c9-pooler.c-2.us-east-1.aws.neon.tech/neondb?sslmode=require"
mlflow.set_tracking_uri(TRACKING_URI)

# Input schema
class BikeInput(BaseModel):
    season: int
    yr: int
    mnth: int
    hr: int
    holiday: int
    weekday: int
    workingday: int
    weathersit: int
    temp: float
    atemp: float
    hum: float
    windspeed: float

# Load models at startup
models = {}

@app.on_event("startup")
def load_models():
    print("Loading models from MLflow...")
    try:
        # Load from model registry
        models["rf"] = mlflow.pyfunc.load_model("models:/BikeSharing_RF/latest")
        print("✓ Random Forest loaded")
    except Exception as e:
        print(f"✗ Random Forest failed: {e}")
    
    try:
        models["xgb"] = mlflow.pyfunc.load_model("models:/BikeSharing_XGB/Production")
        print("✓ XGBoost (Production) loaded")
    except Exception as e:
        print(f"✗ XGBoost failed: {e}")
    
    try:
        models["ridge"] = mlflow.pyfunc.load_model("models:/BikeSharing_Ridge/latest")
        print("✓ Ridge loaded")
    except Exception as e:
        print(f"✗ Ridge failed: {e}")
    
    print(f"Models loaded: {list(models.keys())}")

@app.get("/")
def home():
    return {
        "status": "healthy",
        "loaded_models": list(models.keys()),
        "production_model": "xgb (XGBoost)"
    }

@app.post("/predict/random_forest")
def predict_rf(data: List[BikeInput]):
    if "rf" not in models:
        raise HTTPException(status_code=500, detail="Random Forest model not loaded")
    df = pd.DataFrame([item.dict() for item in data])
    pred = models["rf"].predict(df)
    return {"model": "Random Forest", "predictions": pred.tolist()}

@app.post("/predict/xgboost")
def predict_xgb(data: List[BikeInput]):
    if "xgb" not in models:
        raise HTTPException(status_code=500, detail="XGBoost model not loaded")
    df = pd.DataFrame([item.dict() for item in data])
    pred = models["xgb"].predict(df)
    return {"model": "XGBoost (Production)", "predictions": pred.tolist()}

@app.post("/predict/ridge")
def predict_ridge(data: List[BikeInput]):
    if "ridge" not in models:
        raise HTTPException(status_code=500, detail="Ridge model not loaded")
    df = pd.DataFrame([item.dict() for item in data])
    pred = models["ridge"].predict(df)
    return {"model": "Ridge", "predictions": pred.tolist()}

# For production - use the champion model
@app.post("/predict")
def predict_production(data: List[BikeInput]):
    """Use the production model (XGBoost)"""
    if "xgb" not in models:
        raise HTTPException(status_code=500, detail="Production model not loaded")
    df = pd.DataFrame([item.dict() for item in data])
    pred = models["xgb"].predict(df)
    return {
        "model": "XGBoost",
        "stage": "Production",
        "predictions": pred.tolist()
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
