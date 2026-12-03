FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install only the packages needed for predictions.
COPY requirements-api.txt .
RUN python -m pip install --no-cache-dir -r requirements-api.txt

# Include the API, prediction function, and saved model files.
COPY src/api.py src/predict.py ./src/
COPY models/rop_random_forest.joblib models/rop_input_ranges.json ./models/

# Run the application without administrator privileges.
RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
