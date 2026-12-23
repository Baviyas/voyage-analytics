# Python version matching the environment the model was trained in
FROM python:3.12-slim

# Keep Python output unbuffered and avoid writing .pyc files
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Install dependencies first, so Docker caches this layer when only code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the API code and the saved model files, keeping the same folder layout
COPY api/ ./api/
COPY flight_price_model.joblib model_columns.joblib ./

EXPOSE 5000

# Run the API with gunicorn, a production-grade server
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "api.app:app"]
