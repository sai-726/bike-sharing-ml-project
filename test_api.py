# Test client for FastAPI predictions
import requests
import json
from datetime import datetime

# API base URL
BASE_URL = "http://127.0.0.1:8000"

# Sample input data
sample_data = [
    {
        "season": 1,
        "yr": 0,
        "mnth": 1,
        "hr": 12,
        "holiday": 0,
        "weekday": 1,
        "workingday": 1,
        "weathersit": 1,
        "temp": 0.5,
        "atemp": 0.48,
        "hum": 0.6,
        "windspeed": 0.2
    }
]

print("=" * 70)
print("🚴 Bike Sharing Demand Prediction - API Test Client")
print("=" * 70)

# Test health endpoint
print("\n1️⃣  Testing Health Endpoint...")
try:
    response = requests.get(f"{BASE_URL}/")
    print(f"Status: {response.status_code}")
    print(json.dumps(response.json(), indent=2))
except Exception as e:
    print(f"Error: {e}")

# Test Model 1 - Random Forest
print("\n2️⃣  Testing Model 1 (Random Forest)...")
try:
    response = requests.post(
        f"{BASE_URL}/predict_model1",
        json=sample_data,
        headers={"Content-Type": "application/json"}
    )
    print(f"Status: {response.status_code}")
    result = response.json()
    print(json.dumps(result, indent=2))
    print(f"✓ Predicted demand: {result['predictions'][0]:.2f} bikes")
except Exception as e:
    print(f"Error: {e}")

# Test Model 2 - XGBoost (Production)
print("\n3️⃣  Testing Model 2 (XGBoost - Production) ⭐")
try:
    response = requests.post(
        f"{BASE_URL}/predict_model2",
        json=sample_data,
        headers={"Content-Type": "application/json"}
    )
    print(f"Status: {response.status_code}")
    result = response.json()
    print(json.dumps(result, indent=2))
    print(f"✓ Predicted demand: {result['predictions'][0]:.2f} bikes")
except Exception as e:
    print(f"Error: {e}")

# Test Model 3 - Ridge
print("\n4️⃣  Testing Model 3 (Ridge Regression)...")
try:
    response = requests.post(
        f"{BASE_URL}/predict_model3",
        json=sample_data,
        headers={"Content-Type": "application/json"}
    )
    print(f"Status: {response.status_code}")
    result = response.json()
    print(json.dumps(result, indent=2))
    print(f"✓ Predicted demand: {result['predictions'][0]:.2f} bikes")
except Exception as e:
    print(f"Error: {e}")

# Test batch prediction
print("\n5️⃣  Testing Batch Prediction (3 records)...")
batch_data = [
    {"season": 1, "yr": 0, "mnth": 1, "hr": 8, "holiday": 0, "weekday": 1, "workingday": 1, "weathersit": 1, "temp": 0.3, "atemp": 0.28, "hum": 0.5, "windspeed": 0.15},
    {"season": 2, "yr": 0, "mnth": 6, "hr": 18, "holiday": 0, "weekday": 5, "workingday": 1, "weathersit": 1, "temp": 0.7, "atemp": 0.68, "hum": 0.6, "windspeed": 0.2},
    {"season": 4, "yr": 1, "mnth": 12, "hr": 20, "holiday": 1, "weekday": 6, "workingday": 0, "weathersit": 2, "temp": 0.2, "atemp": 0.18, "hum": 0.7, "windspeed": 0.3}
]

try:
    response = requests.post(
        f"{BASE_URL}/predict_model2",  # Using production model
        json=batch_data,
        headers={"Content-Type": "application/json"}
    )
    print(f"Status: {response.status_code}")
    result = response.json()
    print(f"Model: {result['model_name']} ({result['model_stage']})")
    print(f"Predictions:")
    for i, pred in enumerate(result['predictions'], 1):
        print(f"  Record {i}: {pred:.2f} bikes")
except Exception as e:
    print(f"Error: {e}")

print("\n" + "=" * 70)
print("✅ API Testing Complete!")
print("=" * 70)
