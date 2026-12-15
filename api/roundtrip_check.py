# -*- coding: utf-8 -*-
"""
roundtrip_check.py — решающая проверка конвейера API (round-trip).

Логика: берём РЕАЛЬНЫХ клиентов из Features Layer, восстанавливаем их
«сырые» значения (обратное z-масштабирование), прогоняем через
build_feature_row из api/predictor.py и сравниваем с исходной строкой
таблицы по каждому из 33 признаков.

- Расхождений нет и вероятности совпали -> конвейер API верен, а низкая
  вероятность на нашем «рискованном» профиле означает лишь то, что модель
  выучила другой портрет churner-а. Тогда берём профиль реального ушедшего
  клиента (скрипт напечатает готовый JSON для Swagger).
- Расхождения есть -> виновник виден в таблице ниже.
"""
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split

root = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "predictor_mod", os.path.join(root, "predictor.py"))
pred = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pred)

engine = create_engine(
    "postgresql+psycopg://postgres:ghbrkflyfz22@localhost:5433/churn_db")
df = pd.read_sql('SELECT * FROM features."ecom_customers"', engine)
print(f"Загружено: {df.shape[0]} строк, {df.shape[1]} столбцов")

# --- та же разбивка Train/Test, что в evaluate_final.py ---
X_all = df.drop(columns=["Churn", "id"])
y_all = df["Churn"].astype(int)
_, idx_te = train_test_split(np.arange(len(df)), test_size=0.20,
                             stratify=y_all, random_state=42)
test_df = df.iloc[idx_te].reset_index(drop=True)
churned = test_df[test_df["Churn"].astype(int) == 1].reset_index(drop=True)
print(f"Test: {len(test_df)} строк, ушедших в Test: {len(churned)}")

model, meta = pred.load_model()
features = meta["features"]
SCALED = list(pred.TRAIN_SCALE.keys())

DUMMIES = {
    "PreferredLoginDevice": ["Computer", "Mobile Phone"],
    "PreferredPaymentMode": ["Cash on Delivery", "Credit Card",
                             "Debit Card", "E wallet", "UPI"],
    "Gender": ["Female", "Male"],
    "PreferedOrderCat": ["Fashion", "Grocery", "Laptop & Accessory",
                          "Mobile Phone", "Others"],
    "MaritalStatus": ["Divorced", "Married", "Single"],
}


def decode(r, prefix, options):
    for opt in options:
        if float(r.get(f"{prefix}_{opt}", 0)) == 1.0:
            return opt
    return options[0]


def row_to_raw(r):
    """Строка таблицы (z-score) -> словарь сырых значений для build_feature_row."""
    raw = {}
    for col in SCALED:
        mu, sd = pred.TRAIN_SCALE[col]
        raw[col] = float(r[col]) * sd + mu
    for col in ["CityTier", "NumberOfDeviceRegistered",
                "SatisfactionScore", "Complain"]:
        raw[col] = int(round(float(r[col])))
    for prefix, opts in DUMMIES.items():
        raw[prefix] = decode(r, prefix, opts)
    return raw


diff_rows, proba_orig, proba_rt, n_clipped = [], [], [], 0
for _, r in churned.iterrows():
    raw = row_to_raw(r)
    row_rt, clips, _, _ = pred.build_feature_row(raw)
    n_clipped += len(clips)
    frame = pd.DataFrame([row_rt]).reindex(columns=features, fill_value=0)
    proba_rt.append(float(model.predict_proba(frame)[0][1]))
    orig = {c: float(r[c]) for c in features}
    proba_orig.append(float(model.predict_proba(
        pd.DataFrame([orig]).reindex(columns=features, fill_value=0))[0][1]))
    diff_rows.append({c: abs(row_rt.get(c, 0.0) - orig[c]) for c in features})

diff_df = pd.DataFrame(diff_rows)
print("\n-- Round-trip: максимальное расхождение по признакам --")
print(diff_df.max().sort_values(ascending=False).head(10).round(4).to_string())
print(f"\nСредняя proba на исходных строках:  {np.mean(proba_orig):.3f}  (санити: ~0.889)")
print(f"Средняя proba после round-trip:     {np.mean(proba_rt):.3f}")
print(f"Подрезано винзорированием значений: {n_clipped}")

tol = 0.02
mism = diff_df.max()[diff_df.max() > tol].sort_values(ascending=False)
if len(mism) == 0:
    print("\n>>> ВЫВОД: конвейер API воспроизводит признаки таблицы ВЕРНО.")
    print(">>> Низкая вероятность на «рискованном» профиле — не баг конвейера:")
    print(">>> модель выучила другой портрет churner-а (см. профиль ниже).")
else:
    print("\n>>> ВЫВОД: есть расхождения, вероятный виновник:")
    print(mism.round(4).to_string())

best = int(np.argmax(proba_orig))
r = churned.iloc[best]
raw_demo = row_to_raw(r)
for col in SCALED:
    raw_demo[col] = round(raw_demo[col], 2)
print("\n-- Реальный ушедший клиент из Test (самая высокая proba) --")
print(f"proba по модели: {proba_orig[best]:.4f}")
print("Готовый JSON для Swagger (/predict):")
print(json.dumps(raw_demo, ensure_ascii=False, indent=2))
