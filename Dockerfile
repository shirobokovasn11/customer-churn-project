# Dockerfile — образ REST API предсказания оттока (Блок 5.2)
FROM python:3.11-slim

WORKDIR /app

# Сначала зависимости (кешуется Docker между сборками)
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Код API и модель с метаданными
COPY api/ ./api/
COPY feature_store ./feature_store
COPY churn_model.joblib model_meta.json ./
COPY app_layers.py ./

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
