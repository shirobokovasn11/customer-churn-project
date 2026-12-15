"""Сравнение моделей (задача 3.2): Random Forest, градиентный бустинг, SVM.
Baseline (3.1): логистическая регрессия.
Источник: PostgreSQL, таблица features.ecom_customers.
"""

import pandas as pd
import numpy as np
from scipy.stats import binomtest
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (roc_auc_score, f1_score, precision_score,
                             recall_score, accuracy_score)

# --- 1. Подключение к PostgreSQL ---
DB_URL = "postgresql+psycopg://postgres:ghbrkflyfz22@localhost:5433/churn_db"
engine = create_engine(DB_URL)

# --- 2. Загрузка матрицы признаков ---
df = pd.read_sql('SELECT * FROM features."ecom_customers"', engine)
service_cols = [c for c in df.columns if c.lower() in ("index", "unnamed: 0")]
if service_cols:
    df = df.drop(columns=service_cols)
print(f"Загружено: {df.shape[0]} строк, {df.shape[1]} столбцов")

# --- Устранение утечки: дубликаты признаковых строк (проверено check_duplicates.py) ---
feat_cols = [c for c in df.columns if c not in ("Churn", "id")]
before = len(df)
df = df.drop_duplicates(subset=feat_cols, keep="first").reset_index(drop=True)
print(f"Удалено дубликатов признаковых строк: {before - len(df)} (осталось {len(df)})")


X = df.drop(columns=["Churn"])
y = df["Churn"].astype(int)

# --- 3. То же разбиение, что в baseline (честное сравнение) ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# --- 4. Модели и сетки гиперпараметров ---
models = {
    "Baseline (LogisticRegression)": (
        Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=5000,
                                       random_state=42)),
        ]),
        {"clf__C": [0.1, 1.0, 10.0]},
    ),
    "Random Forest": (
        Pipeline([("clf", RandomForestClassifier(
            class_weight="balanced", random_state=42, n_jobs=-1))]),
        {"clf__n_estimators": [200, 400],
         "clf__max_depth": [5, 10, None],
         "clf__min_samples_leaf": [1, 5, 10]},
    ),
    "Градиентный бустинг (HistGB)": (
        Pipeline([("clf", HistGradientBoostingClassifier(
            class_weight="balanced", random_state=42))]),
        {"clf__learning_rate": [0.05, 0.1, 0.2],
         "clf__max_iter": [200, 400],
         "clf__max_depth": [3, None]},
    ),
    "SVM (RBF)": (
        Pipeline([("scaler", StandardScaler()),
                  ("clf", SVC(class_weight="balanced", probability=True,
                              random_state=42))]),
        {"clf__C": [1.0, 10.0],
         "clf__gamma": ["scale", 0.01]},
    ),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# --- 5. Кросс-валидация с подбором гиперпараметров ---
results, fitted, mcnemar_rows = {}, {}, []
for name, (pipe, grid) in models.items():
    print(f"\nПодбор гиперпараметров: {name}")
    gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1", n_jobs=-1)
    gs.fit(X_train, y_train)
    fitted[name] = gs.best_estimator_

    y_pred = gs.predict(X_test)
    y_prob = gs.predict_proba(X_test)[:, 1]

    results[name] = {
        "CV F1 (best)": gs.best_score_,
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
        "Accuracy": accuracy_score(y_test, y_pred),
    }
    print(f"  Лучшие параметры: {gs.best_params_}")

# --- 6. Тест Макнемара: каждый кандидат против baseline ---
base_pred = fitted["Baseline (LogisticRegression)"].predict(X_test)
for name in models:
    if name.startswith("Baseline"):
        continue
    cand_pred = fitted[name].predict(X_test)
    b = int(((base_pred == 1) & (cand_pred == 0)).sum())  # baseline прав — кандидат ошибся
    c = int(((base_pred == 0) & (cand_pred == 1)).sum())  # кандидат прав — baseline ошибся
    p = binomtest(max(b, c), b + c, 0.5).pvalue if (b + c) > 0 else 1.0
    mcnemar_rows.append((name, b, c, p))

# --- 7. Отчёт в файл ---
lines = []
lines.append("ОТЧЁТ СРАВНЕНИЯ МОДЕЛЕЙ (3.2) — проект «Отток клиентов»")
lines.append("Источник: PostgreSQL, features.ecom_customers")
lines.append("Разделение: Train/Test 80/20, stratify, random_state=42 (как в 3.1)")
lines.append("Кросс-валидация: StratifiedKFold, 5 фолдов, целевая метрика F1")
lines.append("=" * 70)
lines.append("РЕЗУЛЬТАТЫ КРОСС-ВАЛИДАЦИИ И МЕТРИКИ НА TEST")
for name, r in results.items():
    lines.append("-" * 70)
    lines.append(f"{name}")
    lines.append(f"  CV F1 (best):    {r['CV F1 (best)']:.3f}")
    for k in ("Precision", "Recall", "F1", "ROC-AUC", "Accuracy"):
        lines.append(f"  {k:<15} {r[k]:.3f}")
lines.append("")
lines.append("ТЕСТ МАКНЕМАРА (кандидат против baseline)")
lines.append("b — baseline прав, кандидат ошибся; c — кандидат прав, baseline ошибся")
for name, b, c, p in mcnemar_rows:
    signif = "ЗНАЧИМО" if p < 0.05 else "не значимо"
    lines.append(f"{name}: b={b}, c={c}, p={p:.4f} ({signif})")

report = "\n".join(lines)
from src.utils.paths import REPORTS_DIR
report_path = REPORTS_DIR / "model_selection" / "train_models_report.txt"
with open(report_path, "w", encoding="utf-8") as f:
    f.write(report)
print(report)
