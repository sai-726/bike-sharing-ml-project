# Complete Working FastAPI Application for Bike Sharing Predictions
import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List
from datetime import datetime
import os
from dotenv import load_dotenv

load_dotenv()

# Configure AWS credentials
os.environ["AWS_ACCESS_KEY_ID"] = os.getenv("AWS_ACCESS_KEY_ID")
os.environ["AWS_SECRET_ACCESS_KEY"] = os.getenv("AWS_SECRET_ACCESS_KEY")
os.environ["AWS_DEFAULT_REGION"] = os.getenv("AWS_REGION", "us-east-1")

app = FastAPI(
    title="Bike Sharing Demand Prediction API",
    description="Predict bike sharing demand using 3 ML models from MLflow",
    version="1.0.0"
)

# Connect to MLflow
TRACKING_URI = "postgresql://neondb_owner:npg_qGd5AJIWfy6C@ep-rough-river-adup47c9-pooler.c-2.us-east-1.aws.neon.tech/neondb?sslmode=require"
mlflow.set_tracking_uri(TRACKING_URI)

# Input schema
class BikeInput(BaseModel):
    season: int = Field(..., ge=1, le=4)
    yr: int = Field(..., ge=0, le=1)
    mnth: int = Field(..., ge=1, le=12)
    hr: int = Field(..., ge=0, le=23)
    holiday: int = Field(..., ge=0, le=1)
    weekday: int = Field(..., ge=0, le=6)
    workingday: int = Field(..., ge=0, le=1)
    weathersit: int = Field(..., ge=1, le=4)
    temp: float = Field(..., ge=0, le=1)
    atemp: float = Field(..., ge=0, le=1)
    hum: float = Field(..., ge=0, le=1)
    windspeed: float = Field(..., ge=0, le=1)

# Response schema
class PredictionResponse(BaseModel):
    model_name: str
    model_version: str
    model_stage: str
    timestamp: str
    predictions: List[float]
    input_count: int

# Store models
models = {}
model_info = {}

def preprocess_features(df):
    """Convert raw features to match training format (one-hot encoded)"""
    # One-hot encode season
    season_dummies = pd.get_dummies(df['season'], prefix='season', drop_first=True)
    # One-hot encode weathersit
    weather_dummies = pd.get_dummies(df['weathersit'], prefix='weathersit', drop_first=True)
    
    # Drop originals
    df = df.drop(['season', 'weathersit'], axis=1)
    
    # Combine
    df = pd.concat([df, season_dummies, weather_dummies], axis=1)
    
    # Expected columns
    expected_cols = ['yr', 'mnth', 'hr', 'holiday', 'weekday', 'workingday',
                     'temp', 'atemp', 'hum', 'windspeed',
                     'season_2', 'season_3', 'season_4',
                     'weathersit_2', 'weathersit_3', 'weathersit_4']
    
    # Add missing columns
    for col in expected_cols:
        if col not in df.columns:
            df[col] = 0
    
    return df[expected_cols]

@app.on_event("startup")
async def load_models():
    """Load models from MLflow Registry"""
    print("=" * 60)
    print("Loading models from MLflow...")
    print("=" * 60)
    
    try:
        models["model1"] = mlflow.pyfunc.load_model("models:/BikeSharing_RF/latest")
        model_info["model1"] = {"name": "Random Forest", "version": "latest", "stage": "Staging"}
        print("[OK] Model 1 (Random Forest) loaded")
    except Exception as e:
        print(f"[FAIL] Model 1: {e}")
    
    try:
        models["model2"] = mlflow.pyfunc.load_model("models:/BikeSharing_XGB/Production")
        model_info["model2"] = {"name": "XGBoost", "version": "1", "stage": "Production"}
        print("[OK] Model 2 (XGBoost - Production) loaded")
    except Exception as e:
        print(f"[FAIL] Model 2: {e}")
    
    try:
        models["model3"] = mlflow.pyfunc.load_model("models:/BikeSharing_Ridge/latest")
        model_info["model3"] = {"name": "Ridge", "version": "latest", "stage": "Staging"}
        print("[OK] Model 3 (Ridge) loaded")
    except Exception as e:
        print(f"[FAIL] Model 3: {e}")
    
    print("=" * 60)
    print(f"Total models loaded: {len(models)}/3")
    print("=" * 60)

@app.get("/")
def home():
    """Health check"""
    return {
        "status": "healthy",
        "service": "Bike Sharing Prediction API",
        "models_loaded": list(models.keys()),
        "total_models": len(models),
        "endpoints": ["/predict_model1", "/predict_model2", "/predict_model3", "/docs"]
    }

@app.post("/predict_model1", response_model=PredictionResponse)
def predict_model1(data: List[BikeInput]):
    """Predict using Random Forest"""
    if "model1" not in models:
        raise HTTPException(status_code=503, detail="Model 1 not loaded")
    
    df = pd.DataFrame([item.dict() for item in data])
    df = preprocess_features(df)
    predictions = models["model1"].predict(df)
    
    return PredictionResponse(
        model_name=model_info["model1"]["name"],
        model_version=model_info["model1"]["version"],
        model_stage=model_info["model1"]["stage"],
        timestamp=datetime.now().isoformat(),
        predictions=predictions.tolist(),
        input_count=len(data)
    )

@app.post("/predict_model2", response_model=PredictionResponse)
def predict_model2(data: List[BikeInput]):
    """Predict using XGBoost (Production)"""
    if "model2" not in models:
        raise HTTPException(status_code=503, detail="Model 2 not loaded")
    
    df = pd.DataFrame([item.dict() for item in data])
    df = preprocess_features(df)
    predictions = models["model2"].predict(df)
    
    return PredictionResponse(
        model_name=model_info["model2"]["name"],
        model_version=model_info["model2"]["version"],
        model_stage=model_info["model2"]["stage"],
        timestamp=datetime.now().isoformat(),
        predictions=predictions.tolist(),
        input_count=len(data)
    )

@app.post("/predict_model3", response_model=PredictionResponse)
def predict_model3(data: List[BikeInput]):
    """Predict using Ridge"""
    if "model3" not in models:
        raise HTTPException(status_code=503, detail="Model 3 not loaded")
    
    df = pd.DataFrame([item.dict() for item in data])
    df = preprocess_features(df)
    predictions = models["model3"].predict(df)
    
    return PredictionResponse(
        model_name=model_info["model3"]["name"],
        model_version=model_info["model3"]["version"],
        model_stage=model_info["model3"]["stage"],
        timestamp=datetime.now().isoformat(),
        predictions=predictions.tolist(),
        input_count=len(data)
    )

@app.get("/models")
def get_models():
    """Get model information"""
    return {
        "models": model_info,
        "production_model": "model2 (XGBoost)",
        "recommendation": "Use /predict_model2 for best accuracy"
    }

if __name__ == "__main__":
    import uvicorn
    print("\nStarting Bike Sharing Prediction API...")
    print("Server: http://127.0.0.1:8001")
    print("Docs: http://127.0.0.1:8001/docs\n")
    uvicorn.run(app, host="127.0.0.1", port=8001)
