import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, TargetDriftPreset

def run_drift_analysis():
    print("Loading data...")
    # 1. Load Reference (Training data - Past) and Current (Test data - Future)
    reference = pd.read_csv("data/train.csv")
    current = pd.read_csv("data/test.csv")

    # 2. Select Columns to Monitor
    # We exclude 'dteday' (date) and 'cnt' (target) from feature drift, 
    # but we can check Target Drift separately.
    features = [
        'season', 'yr', 'mnth', 'hr', 'holiday', 'weekday', 'workingday',
        'weathersit', 'temp', 'atemp', 'hum', 'windspeed'
    ]

    print("Calculating Data Drift...")
    
    # 3. Create the Report
    # We combine Data Drift (Features) and Target Drift (Prediction Target)
    report = Report(metrics=[
        DataDriftPreset(), 
        TargetDriftPreset()
    ])

    report.run(reference_data=reference, current_data=current)

    # 4. Save Report
    output_path = "data/drift_report.html"
    report.save_html(output_path)
    print(f"✅ Drift Analysis complete! Report saved to {output_path}")
    print("Open this file in your browser to view the graphs.")

if __name__ == "__main__":
    run_drift_analysis()