#!/bin/bash
set -e

echo "========================================"
echo "CALM Demo - Starting..."
echo "========================================"

# Check if models exist, download if not
if [ ! -f "/app/checkpoints/autoencoder/config.json" ]; then
    echo "Downloading CALM-Autoencoder model..."
    python -c "
from huggingface_hub import snapshot_download
snapshot_download('cccczshao/CALM-Autoencoder', local_dir='/app/checkpoints/autoencoder')
print('Autoencoder downloaded.')
"
fi

if [ ! -f "/app/checkpoints/calm-m/config.json" ]; then
    echo "Downloading CALM-M model..."
    python -c "
from huggingface_hub import snapshot_download
snapshot_download('cccczshao/CALM-M', local_dir='/app/checkpoints/calm-m')
print('CALM-M downloaded.')
"
fi

echo "========================================"
echo "Models ready. Starting Web UI..."
echo "========================================"

# Start the web UI
cd /app/poc
exec python webui.py
