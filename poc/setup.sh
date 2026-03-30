#!/bin/bash
# CALM PoC Setup Script
# This script sets up the environment for running CALM demos

set -e

echo "========================================"
echo "CALM PoC Setup"
echo "========================================"

# Check Python version
python_version=$(python3 --version 2>&1 | cut -d' ' -f2 | cut -d'.' -f1,2)
echo "Python version: $python_version"

# Create virtual environment (optional)
if [ ! -d "venv" ]; then
    echo ""
    echo "Creating virtual environment..."
    python3 -m venv venv
    echo "Virtual environment created."
fi

# Activate virtual environment
echo ""
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo ""
echo "Installing dependencies..."
pip install torch>=1.13.0
pip install transformers==4.43.0
pip install huggingface-hub>=0.35.3
pip install accelerate>=0.30.1
pip install safetensors>=0.5.3
pip install tqdm

# Check for CUDA
echo ""
echo "Checking CUDA availability..."
python3 -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"

# Download models from Hugging Face
echo ""
echo "========================================"
echo "Downloading pretrained models..."
echo "========================================"

echo ""
echo "Downloading CALM-Autoencoder (75M params)..."
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('cccczshao/CALM-Autoencoder', local_dir='checkpoints/autoencoder')
print('Autoencoder downloaded.')
"

echo ""
echo "Downloading CALM-M (371M params)..."
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('cccczshao/CALM-M', local_dir='checkpoints/calm-m')
print('CALM-M downloaded.')
"

echo ""
echo "========================================"
echo "Setup Complete!"
echo "========================================"
echo ""
echo "To run the demos:"
echo "  source venv/bin/activate"
echo "  python poc_autoencoder.py  # Compression/Reconstruction demo"
echo "  python poc_generation.py   # Text generation demo"
echo ""
