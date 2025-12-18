import mlflow
from mlflow.tracking import MlflowClient

mlflow.set_tracking_uri('postgresql://neondb_owner:npg_qGd5AJIWfy6C@ep-rough-river-adup47c9-pooler.c-2.us-east-1.aws.neon.tech/neondb?sslmode=require')
client = MlflowClient()

print("Model Registry Status:")
print("=" * 50)

for model_name in ["BikeSharing_XGB", "BikeSharing_RF", "BikeSharing_Ridge"]:
    try:
        versions = client.search_model_versions(f"name='{model_name}'")
        if versions:
            for v in versions:
                print(f"{model_name} v{v.version}: {v.current_stage}")
    except Exception as e:
        print(f"{model_name}: Error - {e}")
