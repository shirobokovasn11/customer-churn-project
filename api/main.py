# -*- coding: utf-8 -*-
"""
api/main.py — REST API предсказания оттока клиентов (Блок 5.1).

Запуск из корня проекта:  uvicorn api.main:app --reload
Swagger (автодокументация):  http://localhost:8000/docs

Эндпоинты:
  GET  /health               — проверка живости (используется Docker);
  POST /predict              — предсказание по введённым признакам (валидация Pydantic);
  GET  /predict/{id}         — предсказание по клиенту из online-хранилища Redis (Блок 4.1).
"""
from fastapi import FastAPI, HTTPException

from api.schemas import ChurnFeatures, ChurnResponse
from api.predictor import predict_churn

# Online-хранилище признаков (Блок 4.1) подключаем мягко: если Redis недоступен,
# GET /predict/{id} отвечает 503, а POST /predict продолжает работать.
try:
    from feature_store.feature_api import get_online_features as fs_get_online
except Exception:
    fs_get_online = None

app = FastAPI(
    title="Customer Churn Prediction API",
    version="1.0.0",
    description="Предсказание вероятности оттока клиента интернет-магазина (Вариант А). "
                "Модель HistGradientBoostingClassifier, порог — из model_meta.json.",
)

# Поля online-хранилища (snake_case из Redis) -> поля схемы (CamelCase).
# Недостающие признаки заменяются значениями по умолчанию (средние по Train).
FS_FIELD_MAP = {
    "tenure_months": "Tenure",
    "days_since_last_order": "DaySinceLastOrder",
    "order_count": "OrderCount",
    "satisfaction_score": "SatisfactionScore",
    "complain": "Complain",
}


@app.get("/health", tags=["service"])
def health():
    """Проверка живости сервиса (health-check для Docker Compose)."""
    return {"status": "ok"}


@app.post("/predict", response_model=ChurnResponse, tags=["prediction"])
def predict(features: ChurnFeatures):
    """Предсказание оттока по признакам одного клиента.

    Вход валидируется Pydantic: диапазоны числовых и наборы категориальных значений.
    Нарушение диапазона -> 422, до модели запрос не доходит.
    """
    try:
        result = predict_churn(features.model_dump())
    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=str(e))
    return result


@app.get("/predict/{customer_id}", response_model=ChurnResponse, tags=["prediction"])
def predict_by_id(customer_id: int):
    """Предсказание оттока по клиенту из online-хранилища (Redis, Блок 4.1).

    Пять ключевых признаков берутся из Redis, остальные — значения по умолчанию.
    """
    if fs_get_online is None:
        raise HTTPException(status_code=503,
                            detail="Online-хранилище недоступно: модуль feature_store не подключён")
    try:
        # feature_api.get_online_features возвращает кортеж (признаки, источник)
        feats, source = fs_get_online(customer_id)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Online-хранилище недоступно: {e}")
    if not feats:
        raise HTTPException(status_code=404,
                            detail=f"Клиент {customer_id} не найден в online-хранилище")

    payload = ChurnFeatures().model_dump()          # значения по умолчанию
    for fs_key, schema_key in FS_FIELD_MAP.items():
        if fs_key in feats and feats[fs_key] not in ("", None):
            try:
                payload[schema_key] = float(feats[fs_key]) if schema_key not in ("Complain",) else int(feats[fs_key])
            except (TypeError, ValueError):
                pass
    return predict_churn(payload)
