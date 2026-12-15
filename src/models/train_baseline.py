"""Baseline-модель: логистическая регрессия (задача 3.1).
Источник: PostgreSQL, таблица features.ecom_customers.
"""

import pandas as pd
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, f1_score, precision_score,
                             recall_score, accuracy_score)

from src.utils.paths import SELECTION_REPORTS_DIR

# --- 1. Подключение к PostgreSQL ---
DB_URL = "postgresql+psycopg://postgres:ghbrkflyfz22@localhost:5433/churn_db"
engine = create_engine(DB_URL)

# --- 2. Загрузка матрицы признаков из слоя features ---
df = pd.read_sql('SELECT * FROM features."ecom_customers"', engine)

# Убираем служебный столбец-индекс, если он попал в таблицу
service_cols = [c for c in df.columns if c.lower() in ("index", "unnamed: 0")]
if service_cols:
    df = df.drop(columns=service_cols)
print(f"Загружено: {df.shape[0]} строк, {df.shape[1]} столбцов")

# --- Устранение утечки: дубликаты признаковых строк ---
feat_cols = [c for c in df.columns if c not in ("Churn", "id")]
before = len(df)
df = df.drop_duplicates(subset=feat_cols, keep="first").reset_index(drop=True)
print(f"Удалено дубликатов признаковых строк: {before - len(df)} (осталось {len(df)})")

X = df.drop(columns=["Churn", "id"])
y = df["Churn"].astype(int)

# --- 3. Разделение Train/Test 80/20 со стратификацией ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print(f"Train: {X_train.shape[0]} строк ({y_train.mean():.1%} оттока)")
print(f"Test:  {X_test.shape[0]} строк ({y_test.mean():.1%} оттока)")

# --- 4. Baseline: логистическая регрессия со стандартизацией ---
model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(
        class_weight="balanced",  # компенсация дисбаланса 1:4,9
        max_iter=5000,
        random_state=42,
    )),
])
model.fit(X_train, y_train)

# --- 5. Оценка на Test ---
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

metrics = {
    "Precision": precision_score(y_test, y_pred),
    "Recall": recall_score(y_test, y_pred),
    "F1": f1_score(y_test, y_pred),
    "ROC-AUC": roc_auc_score(y_test, y_prob),
    "Accuracy": accuracy_score(y_test, y_pred),
}

# --- 6. Анализ ошибок ---
cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

test_df = X_test.copy()
test_df["fact"] = y_test.values
test_df["pred"] = y_pred

fp_df = test_df[(test_df.fact == 0) & (test_df.pred == 1)]  # ложные тревоги
fn_df = test_df[(test_df.fact == 1) & (test_df.pred == 0)]  # пропущенные оттоки

fp_by_tenure = fp_df["TenureGroup_ord"].value_counts().sort_index()
fn_by_tenure = fn_df["TenureGroup_ord"].value_counts().sort_index()

# --- 7. Отчёт в файл ---
lines = []
lines.append("ОТЧЁТ BASELINE-МОДЕЛИ (3.1) — проект «Отток клиентов»")
lines.append("Модель: LogisticRegression(class_weight='balanced')")
lines.append("Предобработка: StandardScaler (стандартизация признаков)")
lines.append("Источник: PostgreSQL, таблица features.ecom_customers")
lines.append("Разделение: Train/Test 80/20, stratify по Churn, random_state=42")
lines.append("=" * 60)
lines.append(f"Train: {X_train.shape[0]} строк, Test: {X_test.shape[0]} строк")
lines.append("")
lines.append("МЕТРИКИ НА TEST")
lines.append("-" * 40)
for k, v in metrics.items():
    lines.append(f"{k:<10} {v:.3f}")
lines.append("")
lines.append("МАТРИЦА ОШИБОК (строки — факт, столбцы — прогноз)")
lines.append(f"TN={tn}  FP={fp}  FN={fn}  TP={tp}")
lines.append("")
lines.append("АНАЛИЗ ОШИБОК ПО СРОКУ ЖИЗНИ КЛИЕНТА (TenureGroup_ord: 0=Новый, 1=Средний, 2=Давний)")
lines.append(f"FP по группам: {dict(fp_by_tenure)}")
lines.append(f"FN по группам: {dict(fn_by_tenure)}")
lines.append("")
lines.append("CLASSIFICATION REPORT")
lines.append(classification_report(y_test, y_pred,
                                   target_names=["Остались", "Ушли"], digits=3))
lines.append("")
lines.append("ТОП-10 КОЭФФИЦИЕНТОВ МОДЕЛИ ПО МОДУЛЮ")
clf = model.named_steps["clf"]
coef = pd.Series(clf.coef_[0], index=X.columns)
top10 = coef.loc[coef.abs().sort_values(ascending=False).index].head(10)
lines.append(top10.to_string())

report = "\n".join(lines)
report_path = SELECTION_REPORTS_DIR / "baseline_report.txt"
with open(report_path, "w", encoding="utf-8") as f:
    f.write(report)
print(report)


