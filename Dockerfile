FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    tesseract-ocr \
    tesseract-ocr-eng \
    tesseract-ocr-ind \
    ffmpeg \
    libmagic1 \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies first (cache layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download spacy model
RUN python -m spacy download en_core_web_sm

# Copy application code
COPY . .

# Install package
RUN pip install --no-cache-dir .

# Create data directories
RUN mkdir -p /app/data/uploads /app/data/processed /app/data/chroma /app/data/temp /app/storage

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "udis.api.main:create_app", "--host", "0.0.0.0", "--port", "8000", "--factory"]
