# src/data_prep.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

def load_and_clean_data(filepath):
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)

    # 1. Normalize Text Fields (Column names to lowercase/strip)
    df.columns = [c.lower().strip() for c in df.columns]

    # 2. Handling Dates (Convert to datetime)
    df['dteday'] = pd.to_datetime(df['dteday'])
    
    # 3. Handling Missing Values (Domain logic: if numeric, fill median)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())

    # 4. Outlier Handling (Clip 'cnt' at 99th percentile to remove extreme spikes)
    # This helps regression stability
    upper_limit = df['cnt'].quantile(0.99)
    df['cnt'] = np.clip(df['cnt'], 0, upper_limit)

    # 5. Encoding Categorical Variables
    # 'season', 'weathersit' are already numeric codes, but for demonstration,
    # let's ensure they are treated correctly. We will One-Hot Encode 'season'
    # to show we can handle categorical data.
    df = pd.get_dummies(df, columns=['season', 'weathersit'], drop_first=True)

    # Remove non-predictive columns (instant is an ID, casual/registered sum up to cnt)
    drop_cols = ['instant', 'casual', 'registered']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    return df

def time_based_split(df):
    # 1. Sort by Date
    print("Sorting data by time...")
    df = df.sort_values(by=['dteday', 'hr']).reset_index(drop=True)

    n = len(df)
    
    # 2. Calculate Split Indices
    train_end = int(n * 0.35)
    val_end = int(n * (0.35 + 0.35)) # 70% point

    # 3. Split
    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    print(f"Data Split Stats:\nTrain: {len(train_df)} ({len(train_df)/n:.2%})\nVal: {len(val_df)} ({len(val_df)/n:.2%})\nTest: {len(test_df)} ({len(test_df)/n:.2%})")

    # 4. Save
    train_df.to_csv("data/train.csv", index=False)
    val_df.to_csv("data/validate.csv", index=False)
    test_df.to_csv("data/test.csv", index=False)
    print("Files saved to data/ folder.")

if __name__ == "__main__":
    # Ensure you downloaded 'hour.csv' to the data folder
    try:
        df = load_and_clean_data("data/hour.csv")
        time_based_split(df)
    except FileNotFoundError:
        print("Error: 'data/hour.csv' not found. Please download the Bike Sharing Dataset.")