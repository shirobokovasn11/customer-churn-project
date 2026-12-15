# -*- coding: utf-8 -*-
"""
diagnose_pipeline.py — локализует расхождение между конвейером API и обучением.

Проверяет две гипотезы:
  H1: Features Layer хранит СЫРЫЕ значения, а API передаёт модели z-score —
      лечится удалением масштабирования из predictor.py.
  H2: Признаки масштабированы, но какой-то производный признак
      (например, CashbackPerOrder) считается иначе, чем при обучении.

Скрипт сам определяет, какая гипотеза верна, и показывает признак-виновник.
"""
import json
import sys
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split


from api.predictor import WINSOR_BOUNDS, build_feature_row

engine = create_engine(
    "postgresql+psycopg://postgres:ghbrkflyfz22@localhost:5433/churn_db"
)

df = pd.read_sql('SELECT * FROM features."ecom_customers"', engine)
# Определяем путь к корневому каталогу проекта
ROOT_DIR = Path(__file__).resolve().parent.parent.parent

meta = json.load(open(ROOT_DIR / "model_meta.json", encoding="utf-8"))
model = joblib.load(ROOT_DIR / "churn_model.joblib")
feats = meta["features"]

print(f"Признаков в модели: {len(feats)}")

# --- Шаг 1. Сырые или масштабированные значения лежат в таблице? ---
print("\n-- Шаг 1. Шкала числовых признаков в Features Layer --")
print(f"{'колонка':34s}{'min':>10s}{'mean':>10s}{'max':>10s}")
for col in WINSOR_BOUNDS:
    s = df[col].astype(float)
    print(f"{col:34s}{s.min():10.3f}{s.mean():10.3f}{s.max():10.3f}")
print("Для сравнения константы API: Tenure mean=10.090 sd=8.323")
t = df["Tenure"].astype(float)
if abs(t.mean()) < 2.0 and t.min() < 0:
    space = "Z-SCORE"
else:
    space = "RAW"
print(f">> Признаки в таблице лежат в виде: {space}")

# --- Шаг 2. Три предсказания: реальный ушедший, конвейер API, сырой профиль ---
X = df.drop(columns=["Churn", "id"]).reindex(columns=feats)
y = df["Churn"].astype(int)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)

proba_te = model.predict_proba(X_te)[:, 1]
pos_churn = np.where(y_te.values == 1)[0]
top = pos_churn[np.argmax(proba_te[pos_churn])]
row_real = X_te.iloc[top]
p_real = float(model.predict_proba(pd.DataFrame([row_real]))[0, 1])
print(f"\n-- Шаг 2. Три предсказания --")
print(f"Реальный ушедший из Test: proba={p_real:.4f}")

risky = {
    "Tenure": 5, "WarehouseToHome": 13, "HourSpendOnApp": 3,
    "NumberOfAddress": 3, "OrderAmountHikeFromlastYear": 15,
    "CouponUsed": 1, "OrderCount": 2, "DaySinceLastOrder": 3,
    "CashbackAmount": 163.28, "CityTier": 1,
    "PreferredLoginDevice": "Mobile Phone", "PreferredPaymentMode": "Credit Card",
    "Gender": "Male", "NumberOfDeviceRegistered": 4,
    "PreferedOrderCat": "Mobile Phone", "SatisfactionScore": 3,
    "MaritalStatus": "Single", "Complain": 1,
}

api_row, clips, v, tg = build_feature_row(risky)
api_s = pd.Series(api_row).reindex(feats, fill_value=0)
p_api = float(model.predict_proba(pd.DataFrame([api_s]))[0, 1])
print(f"Рискованный профиль через конвейер API: proba={p_api:.4f}")

raw = {}
for col, (lo, hi) in WINSOR_BOUNDS.items():
    raw[col] = min(max(float(risky[col]), lo), hi)
raw["CashbackPerOrder"] = round(raw["CashbackAmount"] / raw["OrderCount"], 2)
raw["TenureGroup_ord"] = 0
raw["IsDormant"] = int(raw["DaySinceLastOrder"] > 7)
for col in ["CityTier", "NumberOfDeviceRegistered", "SatisfactionScore", "Complain"]:
    raw[col] = int(risky[col])
for col in ["PreferredLoginDevice", "PreferredPaymentMode", "Gender",
            "PreferedOrderCat", "MaritalStatus"]:
    raw[f"{col}_{risky[col]}"] = 1
raw_s = pd.Series(raw).reindex(feats, fill_value=0)
p_raw = float(model.predict_proba(pd.DataFrame([raw_s]))[0, 1])
print(f"Рискованный профиль БЕЗ z-score (сырой): proba={p_raw:.4f}")

# --- Шаг 3. Где расходятся векторы и какой признак виноват ---
diff = (row_real - api_s).abs().sort_values(ascending=False)
print("\n-- Топ-12 расхождений: реальный ушедший vs конвейер API --")
for f in diff.head(12).index:
    print(f"{f:42s} real={row_real[f]:10.4f}  api={api_s[f]:10.4f}")

print("\n-- Подстановка значений API в реального ушедшего (по одному признаку) --")
print("Если вероятность падает при подстановке одного признака — он и есть виновник:")
found = False
for f in feats:
    r2 = row_real.copy()
    r2[f] = api_s[f]
    p = float(model.predict_proba(pd.DataFrame([r2]))[0, 1])
    if p_real - p > 0.15:
        found = True
        print(f"{f:42s} {row_real[f]:10.4f} -> {api_s[f]:10.4f}   proba {p_real:.3f} -> {p:.3f}")
if not found:
    print("Одиночной подстановкой вероятность не роняется — пришлите вывод целиком.")

print("\n== ИНТЕРПРЕТАЦИЯ ==")
if space == "RAW" and p_raw > 0.25 and p_api < 0.1:
    print("Модель обучена на СЫРЫХ значениях, а API передаёт z-score.")
    print("Лечение: убрать масштабирование из predictor.py — передавать винзорированные сырые значения.")
elif space == "Z-SCORE":
    print("Признаки масштабированы. Виновника смотрите в списке подстановок выше.")
else:
    print("Пришлите вывод целиком — разберу по цифрам.")
