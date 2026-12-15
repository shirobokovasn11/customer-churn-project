"""Проверка дубликатов признаков и пересечения Train/Test."""
import pandas as pd
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split

from src.utils.logger import get_logger

logger = get_logger("check_duplicates")

DB_URL = "postgresql+psycopg://postgres:ghbrkflyfz22@localhost:5433/churn_db"
engine = create_engine(DB_URL)

df = pd.read_sql('SELECT * FROM features."ecom_customers"', engine)
df = df.drop(columns=[c for c in df.columns if c.lower() in ("index", "unnamed: 0")])
X = df.drop(columns=["Churn"])
y = df["Churn"].astype(int)

# Признаки для сравнения строк (id исключаем — он у каждого свой)
feat_cols = [c for c in X.columns if c != "id"]

# 1. Дубликаты строк по признакам во всём датасете
n_dup = X.duplicated(subset=feat_cols).sum()
logger.info(f"Дубликатов строк во всём датасете (по признакам, без id): {n_dup}")

# 2. Сколько строк Test совпадает со строками Train по признакам
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

tr = X_train[feat_cols].fillna(-999).round(6)
te = X_test[feat_cols].fillna(-999).round(6)
train_keys = set(map(tuple, tr.to_numpy()))
overlap = sum(tuple(r) in train_keys for r in te.to_numpy())
logger.info(f"Строк Test, совпадающих со строками Train по признакам: {overlap} из {len(te)}")

# 3. Совпадают ли ответы у дубликатов — проверяем на противоречия
te_idx = [i for i, r in enumerate(te.to_numpy()) if tuple(r) in train_keys]
if te_idx:
    tr_lookup = {tuple(r): lab for r, lab in zip(tr.to_numpy(), y_train.to_numpy())}
    conflicts = sum(1 for i in te_idx if tr_lookup[tuple(te.to_numpy()[i])] != y_test.iloc[i])
    logger.info(f"Из них с ПРОТИВОПОЛОЖНОЙ меткой Churn: {conflicts}")
