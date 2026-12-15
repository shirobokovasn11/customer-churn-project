"""Тесты REST API предсказания оттока (блок 5.1)."""
import pytest
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)

# Реальный ушедший клиент из отложенной выборки Test (proba = 1.0)
RISKY = {
    "Tenure": 1.0,
    "WarehouseToHome": 23.0,
    "HourSpendOnApp": 4.0,
    "NumberOfAddress": 3.0,
    "OrderAmountHikeFromlastYear": 23.0,
    "CouponUsed": 3.0,
    "OrderCount": 6.0,
    "DaySinceLastOrder": 8.0,
    "CashbackAmount": 164.19,
    "CashbackPerOrder": 27.36,
    "CityTier": 1,
    "NumberOfDeviceRegistered": 6,
    "SatisfactionScore": 5,
    "Complain": 1,
    "PreferredLoginDevice": "Computer",
    "PreferredPaymentMode": "Debit Card",
    "Gender": "Female",
    "PreferedOrderCat": "Mobile Phone",
    "MaritalStatus": "Single",
}

CALM = dict(RISKY, Tenure=30.0, Complain=0, PreferedOrderCat="Laptop & Accessory")


def test_predict_valid_returns_200():
    """Валидный запрос возвращает 200 и обязательные поля ответа."""
    r = client.post("/predict", json=RISKY)
    assert r.status_code == 200
    body = r.json()
    assert "churn" in body and "churn_probability" in body
    assert "inference_time_ms" in body


def test_predict_risky_client_churn_1():
    """Реальный ушедший клиент должен получить churn = 1."""
    r = client.post("/predict", json=RISKY)
    assert r.status_code == 200
    body = r.json()
    assert body["churn"] == 1
    assert body["churn_probability"] >= 0.5


def test_predict_calm_client_churn_0():
    """Спокойный лояльный профиль должен получить churn = 0."""
    r = client.post("/predict", json=CALM)
    assert r.status_code == 200
    body = r.json()
    assert body["churn"] == 0
    assert body["churn_probability"] < 0.5


def test_tenure_out_of_range_returns_422():
    """Tenure за пределами допустимого диапазона отклоняется с 422."""
    r = client.post("/predict", json=dict(RISKY, Tenure=999))
    assert r.status_code == 422


def test_negative_tenure_returns_422():
    """Отрицательный Tenure отклоняется с 422."""
    r = client.post("/predict", json=dict(RISKY, Tenure=-5))
    assert r.status_code == 422


def test_missing_field_uses_default():
    """Запрос без обязательного поля проходит: недостающие значения
    заменяются дефолтными (средние значения Train), ответ 200."""
    bad = {k: v for k, v in RISKY.items() if k != "Tenure"}
    r = client.post("/predict", json=bad)
    assert r.status_code == 200, r.text
    response = r.json()
    assert "churn" in response
    assert "churn_probability" in response
    assert 0.0 <= response["churn_probability"] <= 1.0


def test_inference_time_is_fast():
    """Время инференса на тёплом сервере укладывается в требование < 100 мс."""
    client.post("/predict", json=CALM)  # прогрев модели
    r = client.post("/predict", json=RISKY)
    assert r.status_code == 200
    assert r.json()["inference_time_ms"] < 100.0
