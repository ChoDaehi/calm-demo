# CALM Demo Docker Image
# Supports both GPU (CUDA) and CPU

FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY models/ ./models/
COPY poc/ ./poc/
COPY llama3_tokenizer/ ./llama3_tokenizer/

# Create checkpoints directory (models will be downloaded or mounted)
RUN mkdir -p checkpoints/autoencoder checkpoints/calm-m

# Copy startup script
COPY docker-entrypoint.sh /docker-entrypoint.sh
RUN chmod +x /docker-entrypoint.sh

# Expose Gradio port
EXPOSE 7860

# Environment variables
ENV GRADIO_SERVER_NAME=0.0.0.0
ENV GRADIO_SERVER_PORT=7860

ENTRYPOINT ["/docker-entrypoint.sh"]
