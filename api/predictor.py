# -*- coding: utf-8 -*-
"""
api/predictor.py — ядро предсказания для REST API (Блок 5.1).

Конвейер подготовки признаков скопирован ОДИН В ОДИН из app_layers.py
(форма Streamlit), поэтому API считает ровно то же, что и интерфейс:
синонимы категорий → винзорирование IQR → вычисляемые признаки
(CashbackPerOrder, TenureGroup, IsDormant) → кодирование → z-score по Train
→ переиндексация по списку признаков из model_meta.json.

Изменение после устранения утечки: модель обучена без колонки id
(33 признака), поэтому id из входных данных больше не формируется.
"""
import json
import os
import threading
import time

import joblib
import pandas as pd

# --- Параметры конвейера (идентичны app_layers.py) ---
WINSOR_BOUNDS = {
    "Tenure": (0.0, 33.0), "WarehouseToHome": (5.0, 34.0),
    "HourSpendOnApp": (1.0, 4.0), "NumberOfAddress": (1.0, 12.0),
    "OrderAmountHikeFromlastYear": (11.0, 25.5), "CouponUsed": (0.0, 3.0),
    "OrderCount": (1.0, 6.0), "DaySinceLastOrder": (0.0, 14.5),
    "CashbackAmount": (67.86, 276.0)}

TRAIN_SCALE = {
    "Tenure": (10.090, 8.323), "WarehouseToHome": (15.353, 8.054),
    "HourSpendOnApp": (2.932, 0.705), "NumberOfAddress": (4.186, 2.543),
    "OrderAmountHikeFromlastYear": (15.662, 3.569), "CouponUsed": (1.380, 0.966),
    "OrderCount": (2.516, 1.697), "DaySinceLastOrder": (4.401, 3.414),
    "CashbackAmount": (175.674, 44.583), "CashbackPerOrder": (96.342, 50.762)}

SYNONYMS_MAP = {
    "PreferredLoginDevice": {"Phone": "Mobile Phone"},
    "PreferedOrderCat": {"Mobile": "Mobile Phone"},
    "PreferredPaymentMode": {"CC": "Credit Card", "COD": "Cash on Delivery"}}

TG_ORDER = {"Новый": 0, "Средний": 1, "Давний": 2}

_here = os.path.dirname(os.path.abspath(__file__))
MODEL_CANDIDATES = [
    os.path.join(_here, "..", "src", "models", "churn_model.joblib"),  # новый путь
    os.path.join(_here, "..", "churn_model.joblib"),  # существующий путь
    os.path.join(os.getcwd(), "churn_model.joblib"),
    os.path.join(os.path.dirname(os.getcwd()), "churn_model.joblib"),
    os.path.join(_here, "models", "churn_model.joblib"),
]

_lock = threading.Lock()
_model = None
_meta = None


def load_model():
    """Загружает модель и метаданные один раз (кеш на всё время работы API)."""
    global _model, _meta
    if _model is None:
        with _lock:
            if _model is None:
                path = next((p for p in MODEL_CANDIDATES if os.path.exists(p)), None)
                if path is None:
                    raise FileNotFoundError(
                        "churn_model.joblib не найден. Запустите в терминале: python evaluate_final.py")
                meta_path = os.path.join(os.path.dirname(path), "model_meta.json")
                with open(meta_path, encoding="utf-8") as f:
                    _meta = json.load(f)
                import joblib as _joblib
                _model = _joblib.load(path)
    return _model, _meta


def build_feature_row(inp: dict):
    """Ввод API -> та же цепочка преобразований, что при обучении и в Streamlit.

    Возвращает: (строка признаков, список ограниченных значений, словарь после винзорирования, код группы стажа).
    """
    v, clips = dict(inp), []
    for col, mapping in SYNONYMS_MAP.items():
        if v.get(col) in mapping:
            v[col] = mapping[v[col]]
    for col, (lo, hi) in WINSOR_BOUNDS.items():
        x = float(v[col])
        if x < lo or x > hi:
            clips.append({"feature": col, "input": x, "clipped_to": min(max(x, lo), hi)})
            v[col] = min(max(x, lo), hi)
    v["CashbackPerOrder"] = round(float(v["CashbackAmount"]) / float(v["OrderCount"]), 2)
    v["TenureGroup"] = ("Новый" if v["Tenure"] <= 12
                        else "Средний" if v["Tenure"] <= 24 else "Давний")
    v["IsDormant"] = int(float(v["DaySinceLastOrder"]) > 7)
    row = {}
    for col, (mu, sd) in TRAIN_SCALE.items():
        row[col] = (float(v[col]) - mu) / sd
    for col in ["CityTier", "NumberOfDeviceRegistered", "SatisfactionScore",
                "Complain", "IsDormant"]:
        row[col] = int(v[col])
    tg_code = TG_ORDER[v["TenureGroup"]]
    row["TenureGroup_ord"] = tg_code
    for col in ["PreferredLoginDevice", "PreferredPaymentMode", "Gender",
                "PreferedOrderCat", "MaritalStatus"]:
        row[f"{col}_{v[col]}"] = 1
    return row, clips, v, tg_code


def predict_churn(data: dict) -> dict:
    """Полный цикл предсказания для одного клиента: конвейер -> модель -> порог."""
    model, meta = load_model()
    row, clips, v, tg_code = build_feature_row(data)

    features = meta["features"]                    # порядок столбцов из обучения
    frame = pd.DataFrame([row]).reindex(columns=features, fill_value=0)

    t0 = time.perf_counter()
    proba = float(model.predict_proba(frame)[0][1])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    threshold = float(meta.get("threshold", 0.25))
    return {
        "churn": int(proba >= threshold),
        "churn_probability": round(proba, 4),
        "threshold": threshold,
        "inference_time_ms": round(elapsed_ms, 2),
        "clipped": clips,
    }
