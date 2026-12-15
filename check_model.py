# -*- coding: utf-8 -*-
"""
check_model.py — быстрая диагностика расхождения "модель на Test" vs "API".
Запускать из корня проекта:  python check_model.py
"""
import json
import os
import sys

sys.path.insert(0, os.getcwd())

import joblib
import pandas as pd
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split

# --- те же профили, что в Swagger ---
RISKY = {
    "Tenure": 5, "WarehouseToHome": 13, "HourSpendOnApp": 3,
    "NumberOfAddress": 3, "OrderAmountHikeFromlastYear": 15,
    "CouponUsed": 1, "OrderCount": 2, "DaySinceLastOrder": 3,
    "CashbackAmount": 163.28, "CityTier": 3,
    "PreferredLoginDevice": "Mobile Phone",
    "PreferredPaymentMode": "Credit Card", "Gender": "Male",
    "NumberOfDeviceRegistered": 4, "PreferedOrderCat": "Mobile Phone",
    "SatisfactionScore": 3, "MaritalStatus": "Single", "Complain": 1,
}
CALM = {
    "Tenure": 30, "WarehouseToHome": 13, "HourSpendOnApp": 3,
    "NumberOfAddress": 3, "OrderAmountHikeFromlastYear": 15,
    "CouponUsed": 1, "OrderCount": 2, "DaySinceLastOrder": 3,
    "CashbackAmount": 163.28, "CityTier": 3,
    "PreferredLoginDevice": "Mobile Phone",
    "PreferredPaymentMode": "Credit Card", "Gender": "Male",
    "NumberOfDeviceRegistered": 4, "PreferedOrderCat": "Laptop & Accessory",
    "SatisfactionScore": 3, "MaritalStatus": "Married", "Complain": 0,
}

engine = create_engine(
    "postgresql+psycopg://postgres:ghbrkflyfz22@localhost:5433/churn_db"
)
df = pd.read_sql('SELECT * FROM features."ecom_customers"', engine)
print(f"Загружено: {df.shape[0]} строк, {df.shape[1]} столбцов")

meta = json.load(open("model_meta.json", encoding="utf-8"))
features = meta["features"]
X = df[features]
y = df["Churn"].astype(int)
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42)

model = joblib.load("churn_model.joblib")
proba = model.predict_proba(X_te)[:, 1]

print("\n--- Модель на реальных данных Test ---")
print("Средняя proba у РЕАЛЬНО ушедших:",
      round(float(proba[y_te.values == 1].mean()), 3))
print("Средняя proba у РЕАЛЬНО оставшихся:",
      round(float(proba[y_te.values == 0].mean()), 3))

idx = y_te.values == 1
ex = X_te[idx].iloc[0]
print("\nПример реального ушедшего клиента (Test), ключевые признаки (масштабированные):")
print(ex[["Tenure", "Complain", "SatisfactionScore", "NumberOfAddress"]].to_string())
print("proba по модели:",
      round(float(model.predict_proba(ex.to_frame().T)[:, 1][0]), 3))

print("\n--- API-конвейер на тех же профилях ---")
from api.predictor import build_feature_row, predict_churn

for name, prof in [("РИСКОВАННЫЙ", RISKY), ("СПОКОЙНЫЙ", CALM)]:
    res = predict_churn(prof)
    row, clips, v, tg = build_feature_row(prof)
    print(f"\n{name}: proba={res['churn_probability']}, churn={res['churn']}")
    print("  scaled Tenure (API):", round(row["Tenure"], 3),
          "| TenureGroup_ord:", row["TenureGroup_ord"],
          "| IsDormant:", row["IsDormant"])
    if clips:
        print("  clipped:", clips)
