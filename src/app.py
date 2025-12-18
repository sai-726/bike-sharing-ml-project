# src/app.py
import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure AWS credentials for loading models from S3
os.environ["AWS_ACCESS_KEY_ID"] = os.getenv("AWS_ACCESS_KEY_ID")
os.environ["AWS_SECRET_ACCESS_KEY"] = os.getenv("AWS_SECRET_ACCESS_KEY")
os.environ["AWS_DEFAULT_REGION"] = os.getenv("AWS_REGION", "us-east-1")

# Initialize FastAPI
app = FastAPI(title="Bike Sharing Prediction API")

# Configuration - Point to your Remote EC2 Server
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://3.236.207.46:5000")
mlflow.set_tracking_uri(TRACKING_URI)


# Define Input Schema (Matches the dataset structure)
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

# Global dictionary to hold loaded models
models = {}

@app.on_event("startup")
def load_models():
    """
    Load models from the Remote MLflow Registry into memory on startup.
    This ensures predictions are fast (no downloading during the request).
    """
    # Keys are API endpoints, Values are Registry Names
    model_map = {
        "model1": "BikeSharing_RF",
        "model2": "BikeSharing_XGB", 
        "model3": "BikeSharing_Ridge"
    }
    
    print(f"Connecting to MLflow at {TRACKING_URI}...")
    
    for key, registry_name in model_map.items():
        try:
            # Load the latest version ("Production" or version 1)
            model_uri = f"models:/{registry_name}/1"
            print(f"Loading {registry_name} from S3...")
            models[key] = mlflow.pyfunc.load_model(model_uri)
            print(f"Successfully loaded {registry_name}")
        except Exception as e:
            print(f"Error loading {registry_name}: {e}")
            print("   (Did you register the model in the MLflow UI?)")

# --- Endpoints ---

@app.post("/predict_model1")
def predict_rf(data: List[BikeInput]):
    if "model1" not in models:
        raise HTTPException(status_code=500, detail="Random Forest model failed to load.")
    
    # Convert list of JSON objects to DataFrame
    df = pd.DataFrame([item.dict() for item in data])
    pred = models["model1"].predict(df)
    return {"model": "Random Forest", "prediction": pred.tolist()}

@app.post("/predict_model2")
def predict_xgb(data: List[BikeInput]):
    if "model2" not in models:
        raise HTTPException(status_code=500, detail="XGBoost model failed to load.")
    
    df = pd.DataFrame([item.dict() for item in data])
    pred = models["model2"].predict(df)
    return {"model": "XGBoost", "prediction": pred.tolist()}

@app.post("/predict_model3")
def predict_ridge(data: List[BikeInput]):
    if "model3" not in models:
        raise HTTPException(status_code=500, detail="Ridge model failed to load.")
    
    df = pd.DataFrame([item.dict() for item in data])
    pred = models["model3"].predict(df)
    return {"model": "Ridge", "prediction": pred.tolist()}

@app.get("/")
def home():
    return {"status": "healthy", "loaded_models": list(models.keys())}