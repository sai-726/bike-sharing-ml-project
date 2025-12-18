#!/bin/bash
# setup_mlflow_server.sh
# Script to set up MLflow tracking server on EC2 Ubuntu instance

set -e  # Exit on error

echo "=========================================="
echo "MLflow Tracking Server Setup Script"
echo "=========================================="

# Update system packages
echo "Updating system packages..."
sudo apt update && sudo apt upgrade -y

# Install Python and pip
echo "Installing Python 3 and pip..."
sudo apt install -y python3 python3-pip python3-venv

# Install PostgreSQL client (for testing connection)
echo "Installing PostgreSQL client..."
sudo apt install -y postgresql-client

# Create directory for MLflow
echo "Creating MLflow directory..."
mkdir -p ~/mlflow
cd ~/mlflow

# Create virtual environment
echo "Creating Python virtual environment..."
python3 -m venv mlflow_env
source mlflow_env/bin/activate

# Install MLflow and dependencies
echo "Installing MLflow and dependencies..."
pip install --upgrade pip
pip install mlflow psycopg2-binary boto3

# Configure AWS credentials
echo "Configuring AWS credentials..."
mkdir -p ~/.aws
cat > ~/.aws/credentials << EOF
[default]
aws_access_key_id = YOUR_AWS_ACCESS_KEY_ID
aws_secret_access_key = YOUR_AWS_SECRET_ACCESS_KEY
EOF

cat > ~/.aws/config << EOF
[default]
region = us-east-1
output = json
EOF

chmod 600 ~/.aws/credentials
chmod 600 ~/.aws/config

# Set environment variables
echo "Setting environment variables..."
export AWS_ACCESS_KEY_ID=YOUR_AWS_ACCESS_KEY_ID
export AWS_SECRET_ACCESS_KEY=YOUR_AWS_SECRET_ACCESS_KEY
export AWS_DEFAULT_REGION=us-east-1

# Test Neon DB connection
echo "Testing Neon PostgreSQL connection..."
# PGPASSWORD='YOUR_DB_PASSWORD' psql -h YOUR_DB_HOST -U YOUR_DB_USER -d YOUR_DB_NAME -c "SELECT version();" || echo "Warning: Could not connect to Neon DB. Please check credentials."

# Create MLflow start script
echo "Creating MLflow start script..."
cat > ~/mlflow/start_mlflow.sh << 'EOF'
#!/bin/bash
source ~/mlflow/mlflow_env/bin/activate
export AWS_ACCESS_KEY_ID=YOUR_AWS_ACCESS_KEY_ID
export AWS_SECRET_ACCESS_KEY=YOUR_AWS_SECRET_ACCESS_KEY
export AWS_DEFAULT_REGION=us-east-1

mlflow server \
  --backend-store-uri postgresql://YOUR_NEON_DB_CONNECTION_STRING \
  --default-artifact-root s3://YOUR_S3_BUCKET/mlflow-artifacts \
  --host 0.0.0.0 \
  --port 5000
EOF

chmod +x ~/mlflow/start_mlflow.sh

# Create systemd service file
echo "Creating systemd service..."
sudo tee /etc/systemd/system/mlflow-server.service > /dev/null << EOF
[Unit]
Description=MLflow Tracking Server
After=network.target

[Service]
Type=simple
User=$USER
WorkingDirectory=/home/$USER/mlflow
Environment="PATH=/home/$USER/mlflow/mlflow_env/bin"
Environment="AWS_ACCESS_KEY_ID=YOUR_AWS_ACCESS_KEY_ID"
Environment="AWS_SECRET_ACCESS_KEY=YOUR_AWS_SECRET_ACCESS_KEY"
Environment="AWS_DEFAULT_REGION=us-east-1"
ExecStart=/home/$USER/mlflow/start_mlflow.sh
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF

# Reload systemd and enable service
echo "Enabling MLflow service..."
sudo systemctl daemon-reload
sudo systemctl enable mlflow-server.service

# Start MLflow server
echo "Starting MLflow server..."
sudo systemctl start mlflow-server.service

# Check status
echo ""
echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
echo ""
echo "MLflow server status:"
sudo systemctl status mlflow-server.service --no-pager

echo ""
echo "Useful commands:"
echo "  - Check status: sudo systemctl status mlflow-server"
echo "  - View logs: sudo journalctl -u mlflow-server -f"
echo "  - Restart: sudo systemctl restart mlflow-server"
echo "  - Stop: sudo systemctl stop mlflow-server"
echo ""
echo "MLflow UI should be accessible at: http://3.236.207.46:5000"
echo ""
