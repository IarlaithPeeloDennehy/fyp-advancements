#!/usr/bin/env bash
# Pool AI — dependency installer
# Run once: bash install.sh

set -e

echo "=== Pool AI — Installing dependencies ==="

# Try to get pip first
python3 -m ensurepip --upgrade 2>/dev/null || {
    echo "ensurepip not available — trying apt..."
    sudo apt-get update -qq
    sudo apt-get install -y python3-pip python3-venv python3-dev
}

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install packages
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

echo ""
echo "=== Installation complete! ==="
echo ""
echo "Activate the environment:  source .venv/bin/activate"
echo "Run the app:               pool-ai <image_path>"
echo "Run tests:                 pytest tests/unit/"
echo "Run integration tests:     pytest tests/integration/ -m integration"
echo "Start API server:          uvicorn pool_ai.web.api:app --reload"
