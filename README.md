# ML Project - Bike Sharing Demand Prediction

A machine learning project for predicting bike sharing demand using various ML models including Random Forest, Ridge Regression, XGBoost, and H2O AutoML.

## Setup Instructions

### Prerequisites
- Python 3.12 or higher
- uv package manager (recommended) or pip
- AWS Account with S3 bucket
- Neon PostgreSQL database
- EC2 instance for MLflow tracking server

### Installation

#### Option 1: Using uv (Recommended)

1. **Install uv** (if not already installed):
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. **Navigate to project directory**:
   ```bash
   cd ml_project
   ```

3. **Create virtual environment and install dependencies**:
   ```bash
   uv venv
   .venv\Scripts\activate  # On Windows
   # source .venv/bin/activate  # On Mac/Linux
   uv pip install -e .
   ```

#### Option 2: Using pip

1. **Navigate to project directory**:
   ```bash
   cd ml_project
   ```

2. **Create virtual environment**:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # On Windows
   # source .venv/bin/activate  # On Mac/Linux
   ```

3. **Install dependencies**:
   ```bash
   pip install -e .
   ```

### Environment Configuration

**IMPORTANT**: Before running any scripts, configure your environment variables:

1. **The `.env` file is already configured** with your AWS and Neon credentials

2. **Verify configuration**:
   ```bash
   python -c "from dotenv import load_dotenv; import os; load_dotenv(); print('MLflow URI:', os.getenv('MLFLOW_TRACKING_URI'))"
   ```

## Remote MLflow Tracking Server

This project uses a **remote MLflow tracking server** hosted on AWS EC2:
- **Backend Store**: Neon PostgreSQL (experiment metadata)
- **Artifact Store**: AWS S3 (models and plots)
- **MLflow UI**: http://3.236.207.46:5000

### Setting Up the MLflow Server

See [EC2_SETUP_GUIDE.md](EC2_SETUP_GUIDE.md) for detailed instructions on:
- Connecting to your EC2 instance via SSH
- Installing and configuring MLflow server
- Troubleshooting common issues

## Project Structure

```
ml_project/
├── data/               # Data files
│   └── hour.csv       # Source dataset
├── src/               # Source code
│   ├── app.py         # FastAPI application
│   ├── data_prep.py   # Data preparation and splitting
│   ├── train_manual.py # Manual model training
│   ├── automl_h2o.py  # H2O AutoML
│   └── drift_analysis.py # Data drift analysis
├── .env               # Environment variables (gitignored)
├── .env.example       # Environment template
├── setup_mlflow_server.sh # EC2 MLflow setup script
├── EC2_SETUP_GUIDE.md # EC2 setup instructions
├── main.py            # Main entry point
├── pyproject.toml     # Project dependencies
└── README.md          # This file
```

## Usage

### 1. Prepare Data
```bash
python src/data_prep.py
```
This will split the `hour.csv` into train, validate, and test sets.

### 2. Train Models

**Manual training (Random Forest, Ridge, XGBoost):**
```bash
python src/train_manual.py --model_type random_forest
python src/train_manual.py --model_type xgboost
python src/train_manual.py --model_type ridge
```

**AutoML with H2O:**
```bash
python src/automl_h2o.py
```

### 3. Analyze Data Drift
```bash
python src/drift_analysis.py
```
This generates a drift report in `data/drift_report.html`.

### 4. Run API Server
```bash
python src/app.py
```
The FastAPI server will start on `http://localhost:8000`.

**API Endpoints:**
- `GET /` - Health check
- `POST /predict_model1` - Random Forest predictions
- `POST /predict_model2` - XGBoost predictions
- `POST /predict_model3` - Ridge predictions

**Example prediction request:**
```bash
curl -X POST "http://localhost:8000/predict_model1" -H "Content-Type: application/json" -d '[{"season": 1, "yr": 0, "mnth": 1, "hr": 12, "holiday": 0, "weekday": 1, "workingday": 1, "weathersit": 1, "temp": 0.5, "atemp": 0.48, "hum": 0.6, "windspeed": 0.2}]'
```

### 5. View MLflow Experiments

**Remote MLflow UI** (recommended):
Open http://3.236.207.46:5000 in your browser to view experiment tracking.

**Local MLflow UI** (if running locally):
```bash
mlflow ui
```
Open `http://localhost:5000` in your browser.

## Dependencies

Key libraries used:
- **FastAPI** - API framework
- **scikit-learn** - ML models
- **XGBoost** - Gradient boosting
- **H2O** - AutoML
- **MLflow** - Experiment tracking
- **Evidently** - Data drift analysis
- **Pandas & NumPy** - Data manipulation
- **Matplotlib & Seaborn** - Visualization
- **boto3** - AWS S3 integration
- **psycopg2-binary** - PostgreSQL connection
- **python-dotenv** - Environment variable management

## Notes

- The project uses **remote MLflow tracking** on EC2 with Neon PostgreSQL backend and S3 artifact storage
- All runs and artifacts are saved remotely
- Generated plots and reports will be saved in the `data/` directory locally
- Models are logged to MLflow and can be loaded from the remote server for serving

## Troubleshooting

**H2O initialization issues:**
- Ensure Java is installed (H2O requires Java 8+)
- Check that port 54321 is available

**Import errors:**
- Make sure you've activated the virtual environment
- Try reinstalling dependencies: `uv pip install -e .` or `pip install -e .`

**MLflow connection issues:**
- Verify EC2 instance is running
- Check security group allows port 5000
- Verify `.env` file has correct MLFLOW_TRACKING_URI

**AWS S3 access denied:**
- Check AWS credentials in `.env` file
- Verify S3 bucket exists and is accessible

**Neon DB connection failed:**
- Verify Neon database is active
- Check connection string in `.env` file
