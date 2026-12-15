# -*- coding: utf-8 -*-
"""
evaluate_final.py — глубокая оценка финальной модели и подготовка к развертыванию.
Закрывает п. 3.2–3.3 задания:
  * подбор порога классификации (на Train, через кросс-валидацию — без утечки)
  * итоговые метрики на Test: classification_report, confusion matrix, ROC-AUC
  * ROC-кривая, матрица ошибок, permutation importance (графики PNG для отчёта/слайдов)
  * анализ ошибок по сегментам (TenureGroup, Complain)
  * выгрузка модели: churn_model.joblib + model_meta.json + requirements.txt
"""

from src.utils.paths import FIGURES_DIR, MODELS_DIR
import json
import platform
from importlib.metadata import version

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sqlalchemy import create_engine
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (classification_report, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

# ---------- Подключение () ----------
DB_USER = "postgres"
DB_PASS = "ghbrkflyfz22"
DB_HOST = "localhost"
DB_PORT = "5433"
DB_NAME = "churn_db"

engine = create_engine(
    f"postgresql+psycopg://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

df = pd.read_sql('SELECT * FROM features."ecom_customers"', engine)
print(f"Загружено: {df.shape[0]} строк, {df.shape[1]} столбцов")
before = len(df)
df = df.drop_duplicates()
print(f"Удалено дубликатов признаковых строк: {before - len(df)} (осталось {len(df)})")

X = df.drop(columns=["Churn", "id"])
y = df["Churn"].astype(int)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
print(f"Train: {len(X_tr)}, Test: {len(X_te)}")

# ---------- Финальная модель (победитель этапа 3.2) ----------
final = HistGradientBoostingClassifier(learning_rate=0.1, max_iter=400, max_depth=None,
                                       class_weight="balanced", random_state=42)
final.fit(X_tr, y_tr)

# ---------- Подбор порога на Train (кросс-валидация, Test не трогаем) ----------
cv = StratifiedKFold(5, shuffle=True, random_state=42)
proba_tr = cross_val_predict(final, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
print("\n-- Подбор порога (CV на Train, целевая метрика F1) --")
rows = []
for th in np.arange(0.20, 0.81, 0.05):
    pred = (proba_tr >= th).astype(int)
    rows.append((th, f1_score(y_tr, pred), recall_score(y_tr, pred),
                 precision_score(y_tr, pred, zero_division=0)))
thr_df = pd.DataFrame(rows, columns=["threshold", "f1", "recall", "precision"])
print(thr_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
best_th = float(thr_df.loc[thr_df["f1"].idxmax(), "threshold"])
print(f">> Лучший порог: {best_th:.2f} (F1 = {thr_df['f1'].max():.3f})")

# ---------- Оценка на Test (один раз) ----------
proba_te = final.predict_proba(X_te)[:, 1]
pred_te = (proba_te >= best_th).astype(int)

print("\n" + "=" * 70)
print(f"ФИНАЛЬНАЯ МОДЕЛЬ (HistGB), порог {best_th:.2f} — МЕТРИКИ НА TEST")
print("=" * 70)
print(classification_report(y_te, pred_te, digits=3))
print(f"ROC-AUC: {roc_auc_score(y_te, proba_te):.3f}")
cm = confusion_matrix(y_te, pred_te)
print("Матрица ошибок (строки — факт, столбцы — прогноз):")
print(f"TN={cm[0,0]}  FP={cm[0,1]}  FN={cm[1,0]}  TP={cm[1,1]}")

# Пересчёт на 1000 клиентов
tp, fp, fn = cm[1, 1], cm[0, 1], cm[1, 0]
scale = 1000 / len(y_te)
print(f"\nБизнес-пересчёт на 1 000 клиентов:")
print(f"  выявлено уходящих: ~{tp * scale:.0f}, пропущено: ~{fn * scale:.0f},")
print(f"  ложных тревог: ~{fp * scale:.0f}")

# ---------- ROC-кривая ----------
fpr, tpr, _ = roc_curve(y_te, proba_te)
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(fpr, tpr, lw=2, label=f"HistGradientBoosting (ROC-AUC = {roc_auc_score(y_te, proba_te):.3f})")
ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="случайное угадывание")
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC-кривая финальной модели (Test)")
ax.legend(); ax.grid(alpha=0.3)
fig.savefig(FIGURES_DIR / "roc_final.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# ---------- Матрица ошибок ----------
fig, ax = plt.subplots(figsize=(5, 4.5))
im = ax.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=16,
                color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xticks([0, 1], ["прогноз: остался", "прогноз: уйдёт"])
ax.set_yticks([0, 1], ["факт: остался", "факт: уйдёт"])
ax.set_title(f"Матрица ошибок (порог {best_th:.2f})")
fig.colorbar(im)
fig.savefig(FIGURES_DIR / "confusion_final.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# ---------- Важность признаков (permutation importance) ----------
print("\n-- Permutation importance (F1, 10 повторов) --")
pi = permutation_importance(final, X_te, y_te, scoring="f1", n_repeats=10, random_state=42)
imp = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)
print(imp.head(15).round(4).to_string())
fig, ax = plt.subplots(figsize=(7, 6))
imp.head(15)[::-1].plot.barh(ax=ax)
ax.set_title("Важность признаков (permutation importance, F1)")
ax.set_xlabel("снижение F1 при перемешивании признака")
fig.savefig(FIGURES_DIR / "permutation_importance.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# ---------- Анализ ошибок по сегментам ----------
seg = X_te[["TenureGroup_ord", "Complain"]].copy()
seg["y"] = y_te.values
seg["pred"] = pred_te
seg["TenureGroup"] = seg["TenureGroup_ord"].map({0: "Новый", 1: "Средний", 2: "Давний"})
print("\n-- Ошибки по группам стажа --")
print(seg.groupby("TenureGroup").apply(
    lambda d: pd.Series({"FP": int(((d.pred == 1) & (d.y == 0)).sum()),
                         "FN": int(((d.pred == 0) & (d.y == 1)).sum()),
                         "клиентов": len(d)}), include_groups=False).to_string())
print("-- Ошибки по наличию жалобы --")
print(seg.groupby("Complain").apply(
    lambda d: pd.Series({"FP": int(((d.pred == 1) & (d.y == 0)).sum()),
                         "FN": int(((d.pred == 0) & (d.y == 1)).sum()),
                         "клиентов": len(d)}), include_groups=False).to_string())

# ---------- Сохранение отчёта в файл (evaluate_final_report.txt) ----------
from io import StringIO

def seg_table(frame, key):
    return frame.groupby(key).apply(
        lambda d: pd.Series({"FP": int(((d.pred == 1) & (d.y == 0)).sum()),
                             "FN": int(((d.pred == 0) & (d.y == 1)).sum()),
                             "клиентов": len(d)}), include_groups=False).to_string()

cm_tn, cm_fp, cm_fn, cm_tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
report_lines = [
    "ОТЧЁТ ФИНАЛЬНОЙ МОДЕЛИ (evaluate_final.py) — проект «Отток клиентов»",
    "Модель: HistGradientBoostingClassifier (learning_rate=0.1, max_iter=400,",
    "        max_depth=None, class_weight='balanced', random_state=42)",
    "Источник: PostgreSQL, features.ecom_customers",
    "Разделение: Train/Test 80/20, stratify по Churn, random_state=42",
    "=" * 70,
    f"Train: {len(X_tr)} строк, Test: {len(X_te)} строк, признаков: {X.shape[1]}",
    "CustomerID в признаках: " + ("ДА" if "CustomerID" in X.columns else "нет"),
    "",
    "-- Подбор порога (CV на Train, целевая метрика F1) --",
    thr_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"),
    f">> Лучший порог: {best_th:.2f} (CV F1 = {thr_df['f1'].max():.3f})",
    "",
    "=" * 70,
    f"ФИНАЛЬНАЯ МОДЕЛЬ (HistGB), порог {best_th:.2f} — МЕТРИКИ НА TEST",
    "=" * 70,
    classification_report(y_te, pred_te, digits=3),
    f"ROC-AUC: {roc_auc_score(y_te, proba_te):.3f}",
    "Матрица ошибок (строки — факт, столбцы — прогноз):",
    f"TN={cm_tn}  FP={cm_fp}  FN={cm_fn}  TP={cm_tp}",
    "",
    "Бизнес-пересчёт на 1 000 клиентов:",
    f"  выявлено уходящих: ~{tp * scale:.0f}, пропущено: ~{fn * scale:.0f},",
    f"  ложных тревог: ~{fp * scale:.0f}",
    "",
    "-- Permutation importance (F1, 10 повторов), топ-15 --",
    imp.head(15).round(4).to_string(),
    "",
    "-- Ошибки по группам стажа --",
    seg_table(seg, "TenureGroup"),
    "",
    "-- Ошибки по наличию жалобы --",
    seg_table(seg, "Complain"),
    "",
    "Сохранено: churn_model.joblib, model_meta.json, requirements.txt,",
    "roc_final.png, confusion_final.png, permutation_importance.png",
]
with open(MODELS_DIR / "evaluate_final_report.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines) + "\n")
print("\nОтчёт сохранён: evaluate_final_report.txt")

# ---------- Выгрузка артефактов (подготовка к развертыванию) ----------
joblib.dump(final, MODELS_DIR / "churn_model.joblib")
meta = {
    "model": "HistGradientBoostingClassifier",
    "params": {"learning_rate": 0.1, "max_iter": 400, "max_depth": None,
               "class_weight": "balanced", "random_state": 42},
    "threshold": best_th,
    "features": list(X.columns),
    "sklearn_version": sklearn.__version__,
    "python_version": platform.python_version(),
}
with open(MODELS_DIR / "model_meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

req = "\n".join([
    f"# Запуск модели: Python {platform.python_version()}",
    f"scikit-learn=={version('scikit-learn')}",
    f"pandas=={version('pandas')}",
    f"numpy=={version('numpy')}",
    f"joblib=={version('joblib')}",
    f"SQLAlchemy=={version('sqlalchemy')}",
    f"psycopg=={version('psycopg')}",
    f"matplotlib=={version('matplotlib')}",
])
with open(MODELS_DIR / "requirements.txt", "w", encoding="utf-8") as f:
    f.write(req + "\n")

print("\nСохранено: churn_model.joblib, model_meta.json, requirements.txt,")
print("roc_final.png, confusion_final.png, permutation_importance.png")
