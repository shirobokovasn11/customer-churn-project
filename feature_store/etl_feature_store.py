# -*- coding: utf-8 -*-
"""
etl_feature_store.py — Блок 4.1: Offline-хранилище признаков (PostgreSQL).
Схема feature_store, таблица customer_features, SQL-функции
fill_history() и refresh_customer_features(customer_id), загрузка истории.
Обогащение внешними данными: признак usd_rub берётся из справочника
feature_store.exchange_rate (заполняется скриптом web_scraping_enrich.py).
Драйвер psycopg3 — не ломается на русских сообщениях об ошибках сервера.
Повторный запуск безопасен.
"""
import sys

try:
    import psycopg
except ImportError:
    sys.exit('Драйвер psycopg3 не найден. Выполните: pip install "psycopg[binary]"')

PG_CONFIG = {
    "host": "localhost",
    "port": 5433,
    "dbname": "churn_db",
    "user": "postgres",
    "password": "ghbrkflyfz22",
}

TABLE = "feature_store.customer_features"

NUMERIC_TYPES = ("bigint", "integer", "smallint", "numeric", "real",
                 "double precision")

# Ожидаемые столбцы enriched (поиск по именам, регистр не важен)
WANT = {
    "id": "customerid", "tenure": "tenure", "cash": "cashbackamount",
    "oc": "ordercount", "dsl": "daysincelastorder", "ss": "satisfactionscore",
    "complain": "complain", "dormant": "isdormant",
    "group": "tenuregroup", "churn": "churn",
}


def find_enriched(cur):
    """Ищет таблицу, содержащую все нужные столбцы."""
    cur.execute("""
        SELECT table_schema, table_name FROM information_schema.tables
        WHERE table_schema NOT IN ('pg_catalog','information_schema')
    """)
    for schema, table in cur.fetchall():
        cur.execute("""
            SELECT lower(column_name) FROM information_schema.columns
            WHERE table_schema=%s AND table_name=%s
        """, (schema, table))
        cols = {r[0] for r in cur.fetchall()}
        if set(WANT.values()).issubset(cols):
            return schema, table
    return None, None


def make_rate_subquery(cur):
    """Строит скалярный подзапрос актуального курса USD/RUB из справочника
    feature_store.exchange_rate. Имена столбцов определяет по факту.
    Возвращает None, если справочника нет, он пуст или числового
    столбца с курсом в нём не нашлось."""
    cur.execute("""
        SELECT column_name, data_type FROM information_schema.columns
        WHERE table_schema='feature_store' AND table_name='exchange_rate'
        ORDER BY ordinal_position
    """)
    cols = cur.fetchall()
    if not cols:
        return None

    rate_col, order_col = None, None
    for name, typ in cols:
        ln = name.lower()
        if rate_col is None and typ in NUMERIC_TYPES and (
                "rate" in ln or "usd" in ln or "курс" in ln):
            rate_col = name
    if rate_col is None:  # числовых «по имени» не нашлось — берём любой числовой
        for name, typ in cols:
            if typ in NUMERIC_TYPES:
                rate_col = name
                break
    if rate_col is None:
        return None

    for name, typ in cols:
        ln = name.lower()
        if "date" in ln or "time" in ln or ln.endswith("ts") or ln == "id":
            order_col = name
            if "date" in ln or "time" in ln or ln.endswith("ts"):
                break  # дата важнее id
    order = f' ORDER BY "{order_col}" DESC' if order_col else ""
    sub = (f'(SELECT "{rate_col}" FROM feature_store.exchange_rate'
           f'{order} LIMIT 1)')
    return sub


def make_sql(cur, schema, table, rate_expr=None):
    """SELECT с явными приведениями типов и ФАКТИЧЕСКИМИ именами столбцов."""
    cur.execute("""
        SELECT column_name, data_type FROM information_schema.columns
        WHERE table_schema=%s AND table_name=%s
    """, (schema, table))
    # lower -> (реальное имя, тип) — реальные имена нужны в кавычках
    info = {r[0].lower(): (r[0], r[1]) for r in cur.fetchall()}

    def cast(key, to):
        actual, typ = info[WANT[key]]
        c = '"' + actual.replace('"', '""') + '"'
        if typ in NUMERIC_TYPES:
            return f"({c})::{to}"
        # Текстовый столбец: чистим и приводим; пустая строка -> NULL
        return f"NULLIF(TRIM({c}), '')::{to}"

    id_e, ten_e, cash_e = cast("id", "bigint"), cast("tenure", "int"), cast("cash", "numeric")
    oc_e, dsl_e, ss_e = cast("oc", "int"), cast("dsl", "int"), cast("ss", "int")
    cmp_e, dor_e, ch_e = cast("complain", "int"), cast("dormant", "int"), cast("churn", "int")
    grp_actual = info[WANT["group"]][0]
    grp_e = f"NULLIF(TRIM(\"{grp_actual}\"), '')"
    cashback = (f"CASE WHEN COALESCE({oc_e},0) > 0 "
                f"THEN ROUND({cash_e}/{oc_e}::numeric, 2) ELSE 0 END")

    rate_part = f", {rate_expr} AS usd_rub" if rate_expr else ""
    select = (f"SELECT {id_e} AS customer_id, {ten_e} AS tenure_months, "
              f"{cashback} AS cashback_per_order, {dsl_e} AS days_since_last_order, "
              f"{oc_e} AS order_count, {ss_e} AS satisfaction_score, "
              f"{cmp_e} AS complain, {dor_e} AS is_dormant, {grp_e} AS tenure_group, "
              f"{ch_e} AS churn{rate_part} FROM \"{schema}\".\"{table}\"")
    return select


def create_objects(cur, select, with_rate=False):
    """Схема, таблица, индексы и обе SQL-функции."""
    cur.execute("CREATE SCHEMA IF NOT EXISTS feature_store;")
    cur.execute(f"""
        CREATE TABLE IF NOT EXISTS {TABLE} (
            customer_id bigint PRIMARY KEY,
            tenure_months int,
            cashback_per_order numeric(12,2),
            days_since_last_order int,
            order_count int,
            satisfaction_score int,
            complain int,
            is_dormant int,
            tenure_group text,
            churn int,
            usd_rub numeric(12,4),
            updated_at timestamp DEFAULT now()
        );
    """)
    # Для уже существующей таблицы добавляем колонку курса, если её нет
    cur.execute(f"ALTER TABLE {TABLE} ADD COLUMN IF NOT EXISTS usd_rub numeric(12,4);")
    cur.execute(f"CREATE INDEX IF NOT EXISTS idx_cf_dormant ON {TABLE}(is_dormant);")
    cur.execute(f"CREATE INDEX IF NOT EXISTS idx_cf_churn ON {TABLE}(churn);")

    extra_cols = ", usd_rub" if with_rate else ""
    extra_set = (",\n            usd_rub=EXCLUDED.usd_rub") if with_rate else ""

    # Старые функции могли быть созданы с другим типом возврата — пересоздаём
    cur.execute("DROP FUNCTION IF EXISTS feature_store.fill_history();")
    cur.execute("DROP FUNCTION IF EXISTS feature_store.refresh_customer_features(bigint);")

    # 1) Полная перезаливка исторических данных
    cur.execute(f"""
    CREATE OR REPLACE FUNCTION feature_store.fill_history() RETURNS integer
    LANGUAGE plpgsql AS $body$
    DECLARE n integer;
    BEGIN
        INSERT INTO {TABLE}
            (customer_id, tenure_months, cashback_per_order, days_since_last_order,
             order_count, satisfaction_score, complain, is_dormant, tenure_group,
             churn{extra_cols})
        SELECT customer_id, tenure_months, cashback_per_order, days_since_last_order,
               order_count, satisfaction_score, complain, is_dormant, tenure_group,
               churn{extra_cols}
        FROM ({select}) s
        WHERE customer_id IS NOT NULL
        ON CONFLICT (customer_id) DO UPDATE SET
            tenure_months=EXCLUDED.tenure_months,
            cashback_per_order=EXCLUDED.cashback_per_order,
            days_since_last_order=EXCLUDED.days_since_last_order,
            order_count=EXCLUDED.order_count,
            satisfaction_score=EXCLUDED.satisfaction_score,
            complain=EXCLUDED.complain,
            is_dormant=EXCLUDED.is_dormant,
            tenure_group=EXCLUDED.tenure_group,
            churn=EXCLUDED.churn{extra_set},
            updated_at=now();
        GET DIAGNOSTICS n = ROW_COUNT;
        RETURN n;
    END $body$;
    """)

    # 2) Точечное обновление одного клиента (событие нового заказа)
    cur.execute(f"""
    CREATE OR REPLACE FUNCTION feature_store.refresh_customer_features(p_id bigint)
    RETURNS integer
    LANGUAGE plpgsql AS $body$
    DECLARE n integer;
    BEGIN
        INSERT INTO {TABLE}
            (customer_id, tenure_months, cashback_per_order, days_since_last_order,
             order_count, satisfaction_score, complain, is_dormant, tenure_group,
             churn{extra_cols})
        SELECT customer_id, tenure_months, cashback_per_order, days_since_last_order,
               order_count, satisfaction_score, complain, is_dormant, tenure_group,
               churn{extra_cols}
        FROM ({select}) s
        WHERE customer_id = p_id
        ON CONFLICT (customer_id) DO UPDATE SET
            tenure_months=EXCLUDED.tenure_months,
            cashback_per_order=EXCLUDED.cashback_per_order,
            days_since_last_order=EXCLUDED.days_since_last_order,
            order_count=EXCLUDED.order_count,
            satisfaction_score=EXCLUDED.satisfaction_score,
            complain=EXCLUDED.complain,
            is_dormant=EXCLUDED.is_dormant,
            tenure_group=EXCLUDED.tenure_group,
            churn=EXCLUDED.churn{extra_set},
            updated_at=now();
        GET DIAGNOSTICS n = ROW_COUNT;
        RETURN n;
    END $body$;
    """)


def main():
    print("1) Подключаюсь к базе", PG_CONFIG["dbname"], "...")
    try:
        conn = psycopg.connect(**PG_CONFIG, connect_timeout=10)
    except psycopg.OperationalError as e:
        print("ОШИБКА подключения:", e)
        print("Диагностика: пробую служебную базу postgres с тем же паролем...")
        try:
            t = psycopg.connect(host=PG_CONFIG["host"], port=PG_CONFIG["port"],
                                dbname="postgres", user=PG_CONFIG["user"],
                                password=PG_CONFIG["password"], connect_timeout=10)
            t.close()
            print("Пароль верный — проблема в ИМЕНИ базы churn_db. Проверьте имя в pgAdmin.")
        except Exception as e2:
            print("И к базе postgres не подключается:", e2)
            print("Значит, не совпадает ПАРОЛЬ либо сервер не запущен (проверьте службу postgresql).")
        sys.exit(1)
    conn.autocommit = False
    cur = conn.cursor()

    print("2) Ищу слой enriched и сверяю имена столбцов...")
    schema, table = find_enriched(cur)
    if schema is None:
        print("НЕ НАЙДЕНА таблица enriched с нужными столбцами!")
        cur.execute("""
            SELECT table_schema, table_name FROM information_schema.tables
            WHERE table_schema NOT IN ('pg_catalog','information_schema')
        """)
        print("   Таблицы в базе:", [f"{s}.{t}" for s, t in cur.fetchall()])
        sys.exit(1)
    print(f"   enriched = {schema}.{table}")

    print("2b) Проверяю справочник курса USD/RUB (feature_store.exchange_rate)...")
    rate_expr = make_rate_subquery(cur)
    if rate_expr:
        cur.execute(rate_expr)
        rate_val = cur.fetchone()[0]
        print(f"   Курс USD/RUB из справочника: {rate_val} — признак usd_rub будет добавлен.")
    else:
        print("   Справочник курса не найден или пуст — признак usd_rub добавлен не будет.")
    conn.commit()

    select = make_sql(cur, schema, table, rate_expr)
    print("3) Создаю схему, таблицу и SQL-функции fill_history()/refresh_customer_features()...")
    create_objects(cur, select, with_rate=rate_expr is not None)
    conn.commit()

    print("4) Загружаю исторические данные SQL-функцией fill_history()...")
    cur.execute("SELECT feature_store.fill_history();")
    n = cur.fetchone()[0]
    conn.commit()
    print(f"   Загружено/обновлено строк: {n}")

    cur.execute(f"""
        SELECT count(*),
               count(*) FILTER (WHERE is_dormant = 1),
               count(*) FILTER (WHERE churn = 1)
        FROM {TABLE};
    """)
    total, dormant, churn = cur.fetchone()
    print(f"   Всего клиентов: {total}, спящих (is_dormant=1): {dormant}, с оттоком: {churn}")

    if rate_expr:
        cur.execute(f"SELECT min(usd_rub), max(usd_rub) FROM {TABLE};")
        rmin, rmax = cur.fetchone()
        print(f"   Признак usd_rub: {rmin} (у всех строк одинаковый — курс на дату сборки)")

    cur.execute(f"SELECT customer_id FROM {TABLE} ORDER BY customer_id LIMIT 1;")
    row = cur.fetchone()
    if row:
        demo = row[0]
        cur.execute("SELECT feature_store.refresh_customer_features(%s);", (demo,))
        conn.commit()
        print(f"   [демо] refresh_customer_features({demo}) — точечное обновление отработало")

    cur.close()
    conn.close()
    print("Готово: offline-хранилище признаков наполнено.")


if __name__ == "__main__":
    main()
