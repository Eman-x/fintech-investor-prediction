FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[api]"

COPY models ./models

ENV MODEL_PATH=models/model.joblib
EXPOSE 8000

CMD ["uvicorn", "investor_prediction.api:app", "--host", "0.0.0.0", "--port", "8000"]
