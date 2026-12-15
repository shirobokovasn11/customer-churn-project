# eda.py — разведочный анализ данных из PostgreSQL (слой raw)

from pathlib import Path
import pandas as pd
import psycopg
import matplotlib
matplotlib.use("Agg")  # графики сохраняем в файлы, без окон
import matplotlib.pyplot as plt

DB = dict(host="localhost", port=5433, dbname="churn_db",
          user="postgres", password="ghbrkflyfz22")

# Корень проекта: файл лежит в src/analysis — три уровня вверх
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
FIG_DIR = ROOT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

NUM_COLS = ["Churn", "Tenure", "CityTier", "WarehouseToHome", "HourSpendOnApp",
            "NumberOfDeviceRegistered", "SatisfactionScore", "NumberOfAddress",
            "Complain", "CouponUsed", "OrderCount", "DaySinceLastOrder",
            "CashbackAmount", "OrderAmountHikeFromlastYear"]
CAT_COLS = ["PreferredLoginDevice", "PreferredPaymentMode", "Gender",
            "PreferedOrderCat", "MaritalStatus"]

# 1. Загружаем данные из базы
with psycopg.connect(**DB) as conn:
    df = pd.read_sql("SELECT * FROM raw.ecom_customers", conn)
print(f"Из базы: {df.shape[0]} строк, {df.shape[1]} столбцов")
df = df.drop(columns=["id"])  # служебный столбец

# 2. Приводим числовые столбцы из TEXT к числам
#    пустые строки и кривые значения становятся NaN — это и есть пропуски
for c in NUM_COLS:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# 3. Структура и пропуски
print("\n--- Типы данных ---")
print(df[NUM_COLS + CAT_COLS].dtypes)

print("\n--- Пропуски, % ---")
missing = (df[NUM_COLS + CAT_COLS].isna().mean() * 100).round(1)
print(missing[missing > 0].sort_values(ascending=False))

# 4. Статистика числовых признаков
print("\n--- Описательная статистика ---")
print(df[NUM_COLS].describe().T.round(2))

# 5. Категориальные признаки
print("\n--- Категориальные признаки ---")
for c in CAT_COLS:
    print(f"\n{c}:")
    print(df[c].value_counts(dropna=False))

# 6. Сбалансированность целевой переменной
print("\n--- Целевая переменная Churn ---")
print(df["Churn"].value_counts(dropna=False))
print(f"Доля оттока: {df['Churn'].mean() * 100:.1f}%")

# 7. Корреляции числовых признаков с Churn
corr = df[NUM_COLS].corr()
print("\n--- Корреляция с Churn ---")
print(corr["Churn"].drop("Churn").sort_values(ascending=False).round(3))

# 8. Выбросы по правилу IQR
print("\n--- Выбросы (IQR) ---")
for c in ["Tenure", "WarehouseToHome", "CashbackAmount", "DaySinceLastOrder"]:
    q1, q3 = df[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = int(((df[c] < lo) | (df[c] > hi)).sum())
    print(f"{c}: {n_out} выбросов ({n_out / len(df) * 100:.1f}%)")

# 9. Графики для будущих слайдов

# 9.1. Баланс целевой переменной
counts = df["Churn"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(5, 4))
ax.bar(["Остались (0)", "Ушли (1)"], counts.values, color=["#4c72b0", "#c44e52"])
for i, v in enumerate(counts.values):
    ax.text(i, v, str(v), ha="center", va="bottom")
ax.set_title("Распределение целевой переменной Churn")
ax.set_ylabel("Число клиентов")
fig.tight_layout()
fig.savefig(FIG_DIR / "01_target_balance.png", dpi=150)

# 9.2. Корреляции с Churn
churn_corr = corr["Churn"].drop("Churn").sort_values()
fig, ax = plt.subplots(figsize=(7, 6))
ax.barh(churn_corr.index, churn_corr.values,
        color=["#c44e52" if v > 0 else "#4c72b0" for v in churn_corr.values])
ax.set_title("Корреляция признаков с оттоком (Churn)")
ax.axvline(0, color="black", linewidth=0.8)
fig.tight_layout()
fig.savefig(FIG_DIR / "02_corr_with_churn.png", dpi=150)

# 9.3. Пропуски
miss_plot = missing[missing > 0].sort_values()
if len(miss_plot):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(miss_plot.index, miss_plot.values, color="#dd8452")
    for i, v in enumerate(miss_plot.values):
        ax.text(v, i, f" {v}%", va="center")
    ax.set_title("Доля пропусков по признакам, %")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_missing_values.png", dpi=150)

# 9.4. Tenure по классам оттока
fig, ax = plt.subplots(figsize=(6, 4))
for label, color in [(0, "#4c72b0"), (1, "#c44e52")]:
    subset = df[df["Churn"] == label]["Tenure"].dropna()
    ax.hist(subset, bins=30, alpha=0.6, label=f"Churn={label}", color=color, density=True)
ax.set_title("Tenure (месяцы с нами) по классам оттока")
ax.set_xlabel("Tenure")
ax.set_ylabel("Плотность")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "04_tenure_by_churn.png", dpi=150)

print(f"\nГрафики сохранены в {FIG_DIR}")






