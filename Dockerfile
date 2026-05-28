FROM python:3.10-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Expose port 8000 for FastAPI
EXPOSE 8000

# Default command starts the Uvicorn web server
CMD ["uvicorn", "smd_anomaly_detection.app:app", "--host", "0.0.0.0", "--port", "8000"]
