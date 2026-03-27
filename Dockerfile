FROM python:3.11-slim

WORKDIR /app

# Install CPU-only PyTorch first (much smaller than the CUDA version)
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install remaining dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir flask Pillow gunicorn

# Copy app code
COPY . .

# Hugging Face Spaces requires port 7860
RUN mkdir -p uploads results

EXPOSE 7860

CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--timeout", "300", "--workers", "1", "app:app"]
