# FastAPI Application for Bike Sharing Predictions
# Loads 3 models from MLflow Model Registry
import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, validator
from typing import List
from datetime import datetime
import os
from dotenv import load_dotenv

load_dotenv()

# Configure AWS credentials for S3 artifact access
os.environ["AWS_ACCESS_KEY_ID"] = os.getenv("AWS_ACCESS_KEY_ID")
os.environ["AWS_SECRET_ACCESS_KEY"] = os.getenv("AWS_SECRET_ACCESS_KEY")
os.environ["AWS_DEFAULT_REGION"] = os.getenv("AWS_REGION", "us-east-1")

# Initialize FastAPI
app = FastAPI(
    title="Bike Sharing Demand Prediction API",
    description="Predict bike sharing demand using Random Forest, XGBoost, and Ridge models",
    version="1.0.0"
)

# Connect to Neon PostgreSQL (faster than remote EC2)
TRACKING_URI = "postgresql://neondb_owner:npg_qGd5AJIWfy6C@ep-rough-river-adup47c9-pooler.c-2.us-east-1.aws.neon.tech/neondb?sslmode=require"
mlflow.set_tracking_uri(TRACKING_URI)

# Input validation schema
class BikeInput(BaseModel):
    season: int = Field(..., ge=1, le=4, description="Season (1=spring, 2=summer, 3=fall, 4=winter)")
    yr: int = Field(..., ge=0, le=1, description="Year (0=2011, 1=2012)")
    mnth: int = Field(..., ge=1, le=12, description="Month (1-12)")
    hr: int = Field(..., ge=0, le=23, description="Hour (0-23)")
    holiday: int = Field(..., ge=0, le=1, description="Holiday (0=no, 1=yes)")
    weekday: int = Field(..., ge=0, le=6, description="Weekday (0=Sunday, 6=Saturday)")
    workingday: int = Field(..., ge=0, le=1, description="Working day (0=no, 1=yes)")
    weathersit: int = Field(..., ge=1, le=4, description="Weather (1=clear, 2=mist, 3=light rain, 4=heavy rain)")
    temp: float = Field(..., ge=0, le=1, description="Normalized temperature")
    atemp: float = Field(..., ge=0, le=1, description="Normalized feeling temperature")
    hum: float = Field(..., ge=0, le=1, description="Normalized humidity")
    windspeed: float = Field(..., ge=0, le=1, description="Normalized wind speed")
    
    @validator('temp', 'atemp', 'hum', 'windspeed')
    def check_normalized(cls, v):
        if not 0 <= v <= 1:
            raise ValueError('Value must be between 0 and 1')
        return v

# Response schema
class PredictionResponse(BaseModel):
    model_name: str
    model_version: str
    model_stage: str
    timestamp: str
    predictions: List[float]
    input_count: int

# Store loaded models
models = {}
model_info = {}

@app.on_event("startup")
async def load_models():
    """Load models from MLflow Model Registry at startup"""
    print("=" * 60)
    print("Loading models from MLflow Model Registry...")
    print("=" * 60)
    
    # Model 1: Random Forest
    try:
        models["model1"] = mlflow.pyfunc.load_model("models:/BikeSharing_RF/latest")
        model_info["model1"] = {
            "name": "Random Forest",
            "version": "latest",
            "stage": "Staging"
        }
        print("[OK] Model 1 (Random Forest) loaded successfully")
    except Exception as e:
        print(f"[FAIL] Model 1 (Random Forest) failed to load: {e}")
    
    # Model 2: XGBoost (Production)
    try:
        models["model2"] = mlflow.pyfunc.load_model("models:/BikeSharing_XGB/Production")
        model_info["model2"] = {
            "name": "XGBoost",
            "version": "1",
            "stage": "Production"
        }
        print("[OK] Model 2 (XGBoost - Production) loaded successfully")
    except Exception as e:
        print(f"[FAIL] Model 2 (XGBoost) failed to load: {e}")
    
    # Model 3: Ridge
    try:
        models["model3"] = mlflow.pyfunc.load_model("models:/BikeSharing_Ridge/latest")
        model_info["model3"] = {
            "name": "Ridge Regression",
            "version": "latest",
            "stage": "Staging"
        }
        print("[OK] Model 3 (Ridge) loaded successfully")
    except Exception as e:
        print(f"[FAIL] Model 3 (Ridge) failed to load: {e}")
    
    print("=" * 60)
    print(f"Total models loaded: {len(models)}/3")
    print("=" * 60)

def preprocess_features(df):
    """
    Preprocess features to match training data format.
    Converts categorical features (season, weathersit) to one-hot encoded format.
    """
    # One-hot encode season (drop first to avoid dummy trap)
    season_dummies = pd.get_dummies(df['season'], prefix='season', drop_first=True)
    
    # One-hot encode weathersit (drop first to avoid dummy trap)
    weather_dummies = pd.get_dummies(df['weathersit'], prefix='weathersit', drop_first=True)
    
    # Drop original categorical columns
    df = df.drop(['season', 'weathersit'], axis=1)
    
    # Concatenate with dummy variables
    df = pd.concat([df, season_dummies, weather_dummies], axis=1)
    
    # Ensure all expected columns exist (models expect these exact columns)
    expected_cols = ['yr', 'mnth', 'hr', 'holiday', 'weekday', 'workingday',
                     'temp', 'atemp', 'hum', 'windspeed',
                     'season_2', 'season_3', 'season_4',
                     'weathersit_2', 'weathersit_3', 'weathersit_4']
    
    # Add missing columns with 0 values
    for col in expected_cols:
        if col not in df.columns:
            df[col] = 0
    
    # Return only the expected columns in the correct order
    return df[expected_cols]

@app.get("/")
def home():
    """Health check and model status"""
    return {
        "status": "healthy",
        "service": "Bike Sharing Demand Prediction API",
        "models_loaded": list(models.keys()),
        "total_models": len(models),
        "endpoints": [
            "/predict_model1 (Random Forest)",
            "/predict_model2 (XGBoost - Production)",
            "/predict_model3 (Ridge)",
            "/docs (API Documentation)"
        ]
    }

@app.post("/predict_model1", response_model=PredictionResponse)
def predict_model1(data: List[BikeInput]):
    """
    Predict using Random Forest model
    
    - **Model**: Random Forest
    - **Stage**: Staging
    - **Best for**: Balanced predictions with good interpretability
    """
    if "model1" not in models:
        raise HTTPException(status_code=503, detail="Model 1 (Random Forest) not loaded")
    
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
    """
    Predict using XGBoost model (PRODUCTION - Best Performance)
    
    - **Model**: XGBoost
    - **Stage**: Production
    - **Performance**: RMSE 133.94, R² 0.61
    - **Best for**: Most accurate predictions (Champion model)
    """
    if "model2" not in models:
        raise HTTPException(status_code=503, detail="Model 2 (XGBoost) not loaded")
    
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
    """
    Predict using Ridge Regression model
    
    - **Model**: Ridge Regression
    - **Stage**: Staging
    - **Best for**: Linear baseline predictions
    """
    if "model3" not in models:
        raise HTTPException(status_code=503, detail="Model 3 (Ridge) not loaded")
    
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
    """Get information about all loaded models"""
    return {
        "models": model_info,
        "production_model": "model2 (XGBoost)",
        "recommendation": "Use /predict_model2 for best accuracy"
    }

if __name__ == "__main__":
    import uvicorn
    print("\nStarting Bike Sharing Prediction API...")
    print("Server will be available at: http://127.0.0.1:8000")
    print("API Documentation: http://127.0.0.1:8000/docs")
    print("\n")
    uvicorn.run(app, host="127.0.0.1", port=8000)
