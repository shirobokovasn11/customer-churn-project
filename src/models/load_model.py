# -*- coding: utf-8 -*-
"""
load_model.py — загрузка сохранённой модели с проверками окружения.
Демонстрирует корректное развертывание: версии, столбцы, санити-прогноз.
"""

from pathlib import Path
import json
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn

# Определяем путь к корню проекта (файл лежит в src/models — три уровня вверх)
ROOT_DIR = Path(__file__).resolve().parent.parent.parent

# Пути к артефактам в корне проекта
meta_path = ROOT_DIR / "model_meta.json"
model_path = ROOT_DIR / "churn_model.joblib"

# 1. Загрузка файлов
meta = json.load(open(meta_path, encoding="utf-8"))
model = joblib.load(model_path)
print(f"Модель: {meta['model']}, порог {meta['threshold']:.2f}")

checks = []
py_now = platform.python_version()
sk_now = sklearn.__version__
checks.append(("Python", meta["python_version"], py_now, py_now == meta["python_version"]))
checks.append(("scikit-learn", meta["sklearn_version"], sk_now, sk_now == meta["sklearn_version"]))

# 2. Проверка структуры входных данных
feats = meta["features"]
probe = pd.DataFrame(np.zeros((3, len(feats))), columns=feats)
missing = set(feats) - set(probe.columns)
checks.append(("Столбцы", f"{len(feats)} признаков",
               "все на месте" if not missing else f"отсутствуют: {missing}", not missing))

# 3. Санити-прогноз: вероятности конечны и лежат в [0, 1]
proba = model.predict_proba(probe)[:, 1]
ok = bool(np.all(np.isfinite(proba)) and np.all((proba >= 0) & (proba <= 1)))
checks.append(("Санити-предикт", "вероятности в [0,1]", f"{proba.round(3)}", ok))

print("\nПРОВЕРКИ ЗАГРУЗКИ МОДЕЛИ")
failed = False
for name, expect, got, ok in checks:
    print(f"  [{'OK' if ok else 'FAIL'}] {name}: ожидалось {expect}, получено {got}")
    failed |= not ok

pred = (model.predict_proba(probe)[:, 1] >= meta["threshold"]).astype(int)
print(f"\nПрогноз с порогом {meta['threshold']:.2f}: {pred}")
if failed:
    print("ВНИМАНИЕ: есть несовпадения окружения — обновите requirements.txt")
else:
    print("Модель готова к работе.")

