# load_raw.py — чтение Excel и загрузка в PostgreSQL (слой raw)

from src.utils.paths import DATA_RAW_DIR
import pandas as pd
import psycopg

DB = dict(host="localhost", port=5433, dbname="churn_db", user="postgres",
          password="ghbrkflyfz22")

TABLE = "raw.ecom_customers"

# 1. Читаем Excel (лист с данными)
df = pd.read_excel(DATA_RAW_DIR / "E Commerce Dataset.xlsx", sheet_name="E Comm")
print(f"Прочитано из Excel: {df.shape[0]} строк, {df.shape[1]} столбцов")

# 2. Подключаемся и создаём схему raw
with psycopg.connect(**DB) as conn:
    with conn.cursor() as cur:
        cur.execute("CREATE SCHEMA IF NOT EXISTS raw")

    # 3. Создаём таблицу со столбцами из датасета
    cols = []
    for name in df.columns:
        cols.append(f'"{name}" TEXT')
    cols_sql = ",\n    ".join(cols)
    create_sql = f'CREATE TABLE IF NOT EXISTS {TABLE} (\n    id SERIAL PRIMARY KEY,\n    {cols_sql}\n)'
    with conn.cursor() as cur:
        cur.execute(create_sql)
        cur.execute(f"TRUNCATE TABLE {TABLE}")

    # 4. Заливаем данные построчно
    placeholders = ", ".join(["%s"] * len(df.columns))
    col_names = ", ".join(f'"{c}"' for c in df.columns)
    insert_sql = f"INSERT INTO {TABLE} ({col_names}) VALUES ({placeholders})"

    with conn.cursor() as cur:
        for row in df.itertuples(index=False):
            values = ["" if pd.isna(v) else str(v) for v in row]
            cur.execute(insert_sql, values)

    conn.commit()
    print(f"Загружено в {TABLE}")

# 5. Контроль: считаем строки в таблице
with psycopg.connect(**DB) as conn:
    with conn.cursor() as cur:
        cur.execute(f"SELECT COUNT(*) FROM {TABLE}")
        print(f"Строк в таблице: {cur.fetchone()[0]}")



