import mlflow
from mlflow.tracking import MlflowClient

# Set tracking URI to local (connects to same Neon DB)
mlflow.set_tracking_uri('postgresql://neondb_owner:npg_qGd5AJIWfy6C@ep-rough-river-adup47c9-pooler.c-2.us-east-1.aws.neon.tech/neondb?sslmode=require')
client = MlflowClient()

# Promote XGBoost (best model) to Production
model_name = "BikeSharing_XGB"

try:
    # Get the latest version
    versions = client.search_model_versions(f"name='{model_name}'")
    if versions:
        latest_version = versions[0].version
        
        # Transition to Production
        client.transition_model_version_stage(
            name=model_name,
            version=latest_version,
            stage="Production",
            archive_existing_versions=True
        )
        print(f"✅ {model_name} version {latest_version} promoted to Production!")
    else:
        print(f"No versions found for {model_name}")
        
except Exception as e:
    print(f"Error: {e}")

# Optionally, set others to Staging
for model_name in ["BikeSharing_RF", "BikeSharing_Ridge"]:
    try:
        versions = client.search_model_versions(f"name='{model_name}'")
        if versions:
            latest_version = versions[0].version
            client.transition_model_version_stage(
                name=model_name,
                version=latest_version,
                stage="Staging"
            )
            print(f"✅ {model_name} version {latest_version} set to Staging")
    except Exception as e:
        print(f"Error with {model_name}: {e}")

print("\n🎉 Model stages updated!")
print("- XGBoost → Production (Champion)")
print("- Random Forest → Staging")
print("- Ridge → Staging")
