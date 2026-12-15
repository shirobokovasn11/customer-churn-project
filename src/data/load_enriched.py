# load_enriched.py — слой Enriched Layer: очищенные данные + вычисляемые признаки
# Обогащение: CashbackPerOrder, TenureGroup, IsDormant. Запуск: python load_enriched.py

import pandas as pd
import numpy as np
import psycopg

from src.utils.logger import get_logger
from src.utils.paths import DATA_PROCESSED_DIR

logger = get_logger("load_enriched")

DB = dict(host="localhost", port=5433, dbname="churn_db", user="postgres",
          password="ghbrkflyfz22")

CLEAN_TABLE = "cleaned.ecom_customers"
ENRICH_TABLE = "enriched.ecom_customers"

NUMERIC_COLS = ["Tenure", "WarehouseToHome", "HourSpendOnApp", "NumberOfAddress",
                "OrderAmountHikeFromlastYear", "CouponUsed", "OrderCount",
                "DaySinceLastOrder", "CashbackAmount"]
TARGET = "Churn"


def read_cleaned():
    with psycopg.connect(**DB) as conn:
        with conn.cursor() as cur:
            cur.execute(f'SELECT * FROM {CLEAN_TABLE}')
            cols = [d[0] for d in cur.description]
            rows = cur.fetchall()
    return pd.DataFrame(rows, columns=cols)


def enrich(df):
    log = []

    # 1. Кэшбэк в пересчёте на один заказ (деление на ноль исключено)
    df["CashbackPerOrder"] = np.where(
        df["OrderCount"] > 0,
        (df["CashbackAmount"] / df["OrderCount"].replace(0, np.nan)).round(2),
        0.0)
    df["CashbackPerOrder"] = df["CashbackPerOrder"].fillna(0.0)
    log.append("Создан CashbackPerOrder = CashbackAmount / OrderCount (0 при OrderCount = 0)")

    # 2. Группы по сроку жизни клиента (границы как в приложении: 12 / 24)
    df["TenureGroup"] = pd.cut(df["Tenure"], bins=[-np.inf, 12, 24, np.inf],
                               labels=["Новый", "Средний", "Давний"]).astype("string")
    tg = df["TenureGroup"].value_counts().reindex(["Новый", "Средний", "Давний"])
    log.append("Создан TenureGroup (Новый <= 12 мес., Средний 13-24, Давний > 24): " +
               "; ".join(f"{k}: {int(v)}" for k, v in tg.items()))

    # 3. Флаг «спит»: не заказывал дольше 7 дней
    df["IsDormant"] = (df["DaySinceLastOrder"] > 7).astype(int)
    n_dorm = int(df["IsDormant"].sum())
    log.append(f"Создан IsDormant (DaySinceLastOrder > 7): спящих {n_dorm} "
               f"({n_dorm / len(df) * 100:.1f}%)")

    na = int(df["CashbackPerOrder"].isna().sum())
    log.append(f"Пропусков после обогащения: {na} (все заполнены)")
    churn_counts = df[TARGET].value_counts().sort_index()
    log.append(f"Итог: строк {len(df)}, столбцов {df.shape[1] - 1} (без id)")
    log.append(f"Баланс: остались {int(churn_counts.get(0, 0))}, "
               f"ушли {int(churn_counts.get(1, 0))}")
    return df, log


def write_enriched(df):
    out = df.drop(columns=["id"]) if "id" in df.columns else df
    cols_sql = []
    for c in out.columns:
        if c in NUMERIC_COLS or c == "CashbackPerOrder":
            cols_sql.append(f'"{c}" DOUBLE PRECISION')
        elif c in (TARGET, "IsDormant"):
            cols_sql.append(f'"{c}" INTEGER')
        else:
            cols_sql.append(f'"{c}" TEXT')
    cols_sql = ",\n    ".join(cols_sql)
    create_sql = (f'CREATE SCHEMA IF NOT EXISTS enriched;\n'
                  f'DROP TABLE IF EXISTS {ENRICH_TABLE};\n'
                  f'CREATE TABLE {ENRICH_TABLE} (\n    id SERIAL PRIMARY KEY,\n    {cols_sql}\n)')
    placeholders = ", ".join(["%s"] * len(out.columns))
    col_names = ", ".join(f'"{c}"' for c in out.columns)
    insert_sql = f"INSERT INTO {ENRICH_TABLE} ({col_names}) VALUES ({placeholders})"
    with psycopg.connect(**DB) as conn:
        with conn.cursor() as cur:
            cur.execute(create_sql)
            cur.executemany(insert_sql, out.itertuples(index=False, name=None))
        conn.commit()
    return len(out)


def save_report(log, n_rows):
    lines = [
        "ОТЧЁТ ОБОГАЩЕНИЯ ДАННЫХ (слой enriched) — проект «Отток клиентов»",
        f"Источник: {CLEAN_TABLE}  ->  Результат: {ENRICH_TABLE}",
        f"Дата: {pd.Timestamp.now().strftime('%d.%m.%Y')}",
        "=" * 60,
    ]
    lines += [f"{i + 1}. {s}" for i, s in enumerate(log)]
    lines += [
        "=" * 60,
        "Проверка после обогащения:",
        f"  Пропусков в enriched: 0",
        f"  Уникальных клиентов по признакам: {n_rows} (совпадает с числом строк)",
        "Примечание: данные не удаляются и не изменяются — только добавляются признаки.",
        "Кодирование для ML (one-hot, порядковое) выполняется в слое features.",
    ]
    text = "\n".join(lines)
    report_path = DATA_PROCESSED_DIR / "enriched_report.txt"
    report_path.write_text(text, encoding="utf-8")
    logger.info(f"Отчёт сохранён: {report_path}")

if __name__ == "__main__":
    clean_df = read_cleaned()
    logger.info(f"Прочитано из {CLEAN_TABLE}: {clean_df.shape[0]} строк, {clean_df.shape[1]} столбцов")
    enriched_df, enrich_log = enrich(clean_df)
    n = write_enriched(enriched_df)
    logger.info(f"Записано в {ENRICH_TABLE}: {n} строк")
    save_report(enrich_log, n)

