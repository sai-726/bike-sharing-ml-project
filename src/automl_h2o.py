# src/automl_h2o.py
import h2o
from h2o.automl import H2OAutoML
import pandas as pd

def run_automl():
    # Initialize H2O
    h2o.init()

    # Import data
    print("Importing data into H2O...")
    train = h2o.import_file("data/train.csv")
    
    # Identify Predictors and Response
    y = "cnt"
    x = train.columns
    x.remove(y)
    if "dteday" in x: x.remove("dteday") # H2O might struggle with raw dates if not parsed

    # Run AutoML
    # Limiting to max_models=10 to save time, increase for better results
    print("Running H2O AutoML...")
    aml = H2OAutoML(max_models=10, seed=123, project_name="bike_sharing_automl")
    aml.train(x=x, y=y, training_frame=train)

    # View the Leaderboard
    lb = aml.leaderboard
    print(lb.head(rows=10))

    # Save Leaderboard
    lb_df = lb.as_data_frame()
    lb_df.to_csv("data/h2o_leaderboard.csv", index=False)
    print("Leaderboard saved to data/h2o_leaderboard.csv")

    # Suggest Top Algorithms
    print("\nBased on H2O results, select your top 3 manual algorithms.")
    print("Common winners: GBM (XGBoost/LightGBM), DRF (Random Forest), and GLM/DeepLearning.")

if __name__ == "__main__":
    run_automl()