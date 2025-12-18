# src/train_manual.py
import pandas as pd
import numpy as np
import argparse
import mlflow
import mlflow.sklearn
import mlflow.xgboost
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Configuration
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "Bike_Sharing_Regression_V1")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://3.236.207.46:5000")

# Configure AWS credentials for S3 artifact storage
os.environ["AWS_ACCESS_KEY_ID"] = os.getenv("AWS_ACCESS_KEY_ID")
os.environ["AWS_SECRET_ACCESS_KEY"] = os.getenv("AWS_SECRET_ACCESS_KEY")
os.environ["AWS_DEFAULT_REGION"] = os.getenv("AWS_REGION", "us-east-1")


def eval_metrics(actual, pred):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    return rmse, mae, r2

def train(model_type):
    # Load Data
    print(f"Loading data for {model_type}...")
    train_df = pd.read_csv("data/train.csv")
    val_df = pd.read_csv("data/validate.csv")
    test_df = pd.read_csv("data/test.csv")

    # Drop non-feature columns
    drop_cols = ['dteday', 'cnt']
    X_train = train_df.drop(columns=drop_cols)
    y_train = train_df['cnt']
    X_val = val_df.drop(columns=drop_cols)
    y_val = val_df['cnt']
    X_test = test_df.drop(columns=drop_cols)
    y_test = test_df['cnt']

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name=f"Manual_{model_type}"):
        print(f"Training {model_type}...")
        
        # Select Model
        if model_type == "random_forest":
            params = {"n_estimators": 100, "max_depth": 10, "random_state": 42}
            model = RandomForestRegressor(**params)
        elif model_type == "xgboost":
            params = {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 6, "random_state": 42}
            model = xgb.XGBRegressor(**params)
        elif model_type == "ridge":
            params = {"alpha": 1.0, "random_state": 42}
            model = Ridge(**params)
        else:
            raise ValueError("Unknown model type")

        # Train
        model.fit(X_train, y_train)

        # Predict
        val_preds = model.predict(X_val)
        test_preds = model.predict(X_test)

        # Evaluate (Using Test set for final metrics reporting)
        rmse, mae, r2 = eval_metrics(y_test, test_preds)
        print(f"  Test RMSE: {rmse:.2f}")
        print(f"  Test MAE: {mae:.2f}")
        print(f"  Test R2: {r2:.2f}")

        # Logging to MLflow
        mlflow.log_params(params)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)

        # Log Model
        if model_type == "xgboost":
            mlflow.xgboost.log_model(model, "model")
        else:
            mlflow.sklearn.log_model(model, "model")

        # Create and Log Artifact (Prediction vs Actual Plot)
        plt.figure(figsize=(10, 6))
        plt.scatter(y_test, test_preds, alpha=0.3)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
        plt.xlabel("Actual")
        plt.ylabel("Predicted")
        plt.title(f"Actual vs Predicted - {model_type}")
        plot_path = f"data/{model_type}_plot.png"
        plt.savefig(plot_path)
        mlflow.log_artifact(plot_path)
        plt.close()
        
        print(f"Run completed. Logged to MLflow.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", type=str, required=True, 
                        choices=["random_forest", "xgboost", "ridge"])
    args = parser.parse_args()
    train(args.model_type)