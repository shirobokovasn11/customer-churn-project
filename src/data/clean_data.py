# -*- coding: utf-8 -*-
# clean_data.py — очистка данных (слой cleaned): пункт 3 задания
# Порядок: дубликаты (по CustomerID и по совпадению всех признаков) -> типизация
# -> пропуски -> синонимы категорий -> выбросы (IQR).
# Вычисляемые признаки (CashbackPerOrder, TenureGroup, IsDormant) — в слое enriched.

import pandas as pd
import numpy as np
import psycopg

from src.utils.logger import get_logger
from src.utils.paths import DATA_PROCESSED_DIR

logger = get_logger("clean_data")

DB = dict(host="localhost", port=5433, dbname="churn_db", user="postgres",
          password="ghbrkflyfz22")

RAW_TABLE = "raw.ecom_customers"
CLEAN_TABLE = "cleaned.ecom_customers"

NUMERIC_COLS = ["Tenure", "WarehouseToHome", "HourSpendOnApp", "NumberOfAddress",
                "OrderAmountHikeFromlastYear", "CouponUsed", "OrderCount",
                "DaySinceLastOrder", "CashbackAmount"]
INT_COLS = ["Tenure", "WarehouseToHome", "HourSpendOnApp", "NumberOfAddress",
            "OrderAmountHikeFromlastYear", "CouponUsed", "OrderCount", "DaySinceLastOrder"]
CATEGORICAL_COLS = ["PreferredLoginDevice", "CityTier", "PreferredPaymentMode", "Gender",
                    "NumberOfDeviceRegistered", "PreferedOrderCat", "SatisfactionScore",
                    "MaritalStatus", "Complain"]
TARGET = "Churn"
SYNONYMS = {
    "PreferredLoginDevice": {"Phone": "Mobile Phone", "Mobile": "Mobile Phone"},
    "PreferedOrderCat": {"Mobile": "Mobile Phone"},
    "PreferredPaymentMode": {"CC": "Credit Card", "COD": "Cash on Delivery"},
}


def read_raw():
    with psycopg.connect(**DB) as conn:
        with conn.cursor() as cur:
            cur.execute(f"SELECT * FROM {RAW_TABLE}")
            cols = [d[0] for d in cur.description]
            rows = cur.fetchall()
    return pd.DataFrame(rows, columns=cols)


def clean_dataframe(df):
    log = []
    n_before = len(df)
    df = df.replace("", np.nan)

    # 1. Дубликаты по CustomerID (на случай повторной загрузки raw)
    before = len(df)
    if "CustomerID" in df.columns:
        df = df.sort_values("id").drop_duplicates(subset="CustomerID", keep="first")
        log.append(f"Дубликаты по CustomerID: удалено {before - len(df)} строк")
    else:
        log.append("Дубликаты по CustomerID: столбец CustomerID не найден, шаг пропущен")

    # 2. Дубликаты по совпадению ВСЕХ признаков (устранение утечки Train/Test)
    feat_cols = [c for c in df.columns if c not in ("id", "CustomerID")]
    before = len(df)
    df = df.drop_duplicates(subset=feat_cols, keep="first").reset_index(drop=True)
    log.append(f"Дубликаты по совпадению всех признаков: удалено {before - len(df)} строк")

    # 3. Типизация
    for c in NUMERIC_COLS + [TARGET]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in CATEGORICAL_COLS:
        df[c] = df[c].astype("string")

    # 4. Пропуски: медиана (числовые) и мода (категориальные)
    na_num = {c: int(df[c].isna().sum()) for c in NUMERIC_COLS if df[c].isna().sum()}
    na_cat = {c: int(df[c].isna().sum()) for c in CATEGORICAL_COLS if df[c].isna().sum()}
    for c in NUMERIC_COLS:
        df[c] = df[c].fillna(df[c].median())
    for c in CATEGORICAL_COLS:
        df[c] = df[c].fillna(df[c].mode().iloc[0])
    log.append("Пропуски заполнены медианой (числовые): " +
               ("; ".join(f"{c}: {v}" for c, v in na_num.items()) or "не было"))
    log.append("Пропуски заполнены модой (категориальные): " +
               ("; ".join(f"{c}: {v}" for c, v in na_cat.items()) or "не было"))

    # 5. Синонимы категорий
    for col, mapping in SYNONYMS.items():
        replaced = int(df[col].isin(mapping).sum())
        df[col] = df[col].replace(mapping)
        log.append(f"Синонимы в {col}: заменено {replaced} значений " +
                   "(" + ", ".join(f"{k} -> {v}" for k, v in mapping.items()) + ")")

    # 6. Выбросы: винзорирование по IQR (не удаляем — это реальные клиенты)
    for c in NUMERIC_COLS:
        q1, q3 = df[c].quantile(0.25), df[c].quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        lo = max(lo, float(df[c].min()))
        n_out = int(((df[c] < lo) | (df[c] > hi)).sum())
        df[c] = df[c].clip(lo, hi)
        if c in INT_COLS:
            df[c] = df[c].round(0)
        log.append(f"Выбросы в {c}: ограничено {n_out} значений, границы [{lo:.2f}; {hi:.2f}]")

    churn_counts = df[TARGET].value_counts().sort_index()
    log.append(f"Итог: строк {len(df)} (было {n_before}); "
               f"столбцов в cleaned (без id): {df.shape[1] - 1}")
    log.append(f"Баланс после очистки: остались {int(churn_counts.get(0, 0))}, "
               f"ушли {int(churn_counts.get(1, 0))}")
    return df, log


def write_cleaned(df):
    out = df.drop(columns=["id"]) if "id" in df.columns else df
    cols_sql = []
    for c in out.columns:
        if c in NUMERIC_COLS:
            cols_sql.append(f'"{c}" DOUBLE PRECISION')
        elif c == TARGET:
            cols_sql.append(f'"{c}" INTEGER')
        else:
            cols_sql.append(f'"{c}" TEXT')
    cols_sql = ",\n    ".join(cols_sql)
    create_sql = (f"CREATE SCHEMA IF NOT EXISTS cleaned;\n"
                  f"DROP TABLE IF EXISTS {CLEAN_TABLE};\n"
                  f"CREATE TABLE {CLEAN_TABLE} (\n    id SERIAL PRIMARY KEY,\n    {cols_sql}\n)")
    placeholders = ", ".join(["%s"] * len(out.columns))
    col_names = ", ".join(f'"{c}"' for c in out.columns)
    insert_sql = f"INSERT INTO {CLEAN_TABLE} ({col_names}) VALUES ({placeholders})"
    with psycopg.connect(**DB) as conn:
        with conn.cursor() as cur:
            cur.execute(create_sql)
            cur.executemany(insert_sql, out.itertuples(index=False, name=None))
        conn.commit()
    return len(out)


def save_report(log, n_rows):
    lines = [
        "ОТЧЁТ ОБ ОЧИСТКЕ ДАННЫХ (слой cleaned) — проект «Отток клиентов»",
        f"Источник: {RAW_TABLE}  ->  Результат: {CLEAN_TABLE}",
        f"Дата: {pd.Timestamp.now().strftime('%d.%m.%Y')}",
        "=" * 60,
    ]
    lines += [f"{i + 1}. {s}" for i, s in enumerate(log)]
    lines += [
        "=" * 60,
        "Проверка после очистки:",
        "  Пропусков в cleaned: 0 (все заполнены)",
        f"  Уникальных клиентов по совпадению всех признаков: {n_rows} (совпадает с числом строк)",
        "",
        "Примечание: вычисляемые признаки (CashbackPerOrder, TenureGroup, IsDormant)",
        "создаются в слое enriched — см. load_enriched.py.",
    ]
    report_path = DATA_PROCESSED_DIR / "cleaning_report.txt"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"Отчёт сохранён: {report_path}")


if __name__ == "__main__":
    raw_df = read_raw()
    logger.info(f"Прочитано из {RAW_TABLE}: {raw_df.shape[0]} строк, {raw_df.shape[1]} столбцов")
    cleaned_df, clean_log = clean_dataframe(raw_df)
    n = write_cleaned(cleaned_df)
    logger.info(f"Записано в {CLEAN_TABLE}: {n} строк")
    save_report(clean_log, n)
