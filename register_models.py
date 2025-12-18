import mlflow
from mlflow.tracking import MlflowClient

# Set tracking URI
mlflow.set_tracking_uri('http://3.238.99.201:5000')
client = MlflowClient()

# Get experiment
exp = client.get_experiment_by_name('Bike_Sharing_Regression_V1')
if not exp:
    print("Experiment not found!")
    exit(1)

# Get all runs
runs = client.search_runs(exp.experiment_id)

# Register each model
for run in runs:
    run_name = run.data.tags.get('mlflow.runName', '')
    if 'random_forest' in run_name.lower():
        model_name = 'BikeSharing_RF'
    elif 'xgboost' in run_name.lower():
        model_name = 'BikeSharing_XGB'
    elif 'ridge' in run_name.lower():
        model_name = 'BikeSharing_Ridge'
    else:
        continue
    
    try:
        # Create registered model if it doesn't exist
        try:
            client.create_registered_model(model_name)
            print(f"Created registered model: {model_name}")
        except Exception as e:
            print(f"Model {model_name} already exists or error: {e}")
        
        # Create model version
        model_uri = f"runs:/{run.info.run_id}/model"
        mv = client.create_model_version(model_name, model_uri, run.info.run_id)
        print(f"Registered {model_name} version {mv.version}")
    except Exception as e:
        print(f"Error registering {model_name}: {e}")

print("\nAll models registered successfully!")
