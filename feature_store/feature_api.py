# -*- coding: utf-8 -*-
"""
БЛОК 4, п. 4.1 — Python API для чтения из online-хранилища (Redis).

Основная функция:
    get_online_features(customer_id) -> (dict признаков, источник)

Паттерн read-through: сначала пробуем Redis (миллисекунды); при промахе
кэша читаем клиента из offline-хранилища PostgreSQL и прогреваем Redis,
чтобы следующий запрос был быстрым.

Запуск с демонстрацией: python feature_api.py demo
"""
import sys

import os

import psycopg2

try:
    import redis
except ImportError:
    redis = None
try:
    import fakeredis
except ImportError:
    fakeredis = None

PG_CONFIG = {
    "host": os.getenv("POSTGRES_HOST", "localhost"),
    "port": int(os.getenv("POSTGRES_PORT", "5433")),
    "dbname": os.getenv("POSTGRES_DB", "churn_db"),
    "user": os.getenv("POSTGRES_USER", "postgres"),
    "password": os.getenv("POSTGRES_PASSWORD", "ghbrkflyfz22"),
}

KEY_PREFIX = "churn:features:"
INDEX_KEY = "churn:features:index"
TTL_SECONDS = 30 * 24 * 3600

FIELDS = ["tenure_months", "cashback_per_order", "days_since_last_order",
          "order_count", "satisfaction_score", "complain",
          "is_dormant", "tenure_group", "usd_rub"]


def get_redis():
    if redis is not None:
        try:
            r = redis.Redis(
                host=os.getenv("REDIS_HOST", "localhost"),
                port=int(os.getenv("REDIS_PORT", "6379")),
                decode_responses=True)
            r.ping()
            return r
        except Exception:
            pass
    if fakeredis is not None:
        print("[info] Redis недоступен — использую fakeredis (in-memory)")
        return fakeredis.FakeStrictRedis(decode_responses=True)
    sys.exit("Ни redis, ни fakeredis не установлены: pip install redis fakeredis")


def fetch_from_postgres(customer_id):
    """Чтение одного клиента из offline-хранилища (PostgreSQL)."""
    conn = psycopg2.connect(**PG_CONFIG)
    cur = conn.cursor()
    cur.execute(
        f"SELECT customer_id, {', '.join(FIELDS)} "
        "FROM feature_store.customer_features WHERE customer_id = %s",
        (customer_id,))
    row = cur.fetchone()
    cur.close()
    conn.close()
    if row is None:
        return None
    return {f: ("" if v is None else str(v)) for f, v in zip(FIELDS, row[1:])}


def warmup_cache(r):
    """Если онлайн-хранилище пусто (например, fakeredis живёт только внутри
    одного процесса) — наполняем его всеми признаками из PostgreSQL,
    как это делает materialize_to_redis.py."""
    if r.exists(INDEX_KEY):
        return  # кэш уже наполнен
    conn = psycopg2.connect(**PG_CONFIG)
    cur = conn.cursor()
    cur.execute(
        f"SELECT customer_id, {', '.join(FIELDS)} "
        "FROM feature_store.customer_features ORDER BY customer_id")
    rows = cur.fetchall()
    cur.close()
    conn.close()

    pipe = r.pipeline()
    for row in rows:
        cid = str(row[0])
        data = {f: ("" if v is None else str(v)) for f, v in zip(FIELDS, row[1:])}
        key = KEY_PREFIX + cid
        pipe.hset(key, mapping=data)
        pipe.expire(key, TTL_SECONDS)
        pipe.sadd(INDEX_KEY, cid)
    pipe.execute()
    print(f"[warmup] Онлайн-хранилище было пусто — наполнено из PostgreSQL: {len(rows)} клиентов")


def get_online_features(customer_id, r=None):
    """Главная функция API: признаки клиента из online-хранилища.

    Возвращает кортеж (признаки_или_None, источник), источник —
    "redis" (быстрый путь) или "postgres (прогрев кэша)" (cache miss).
    """
    r = r or get_redis()
    key = KEY_PREFIX + str(customer_id)
    data = r.hgetall(key)
    if data:
        return data, "redis"
    row = fetch_from_postgres(customer_id)
    if row is None:
        return None, "not_found"
    pipe = r.pipeline()
    pipe.hset(key, mapping=row)
    pipe.expire(key, TTL_SECONDS)
    pipe.sadd(INDEX_KEY, str(customer_id))
    pipe.execute()
    return row, "postgres (прогрев кэша)"


def demo():
    r = get_redis()
    warmup_cache(r)

    conn = psycopg2.connect(**PG_CONFIG)
    cur = conn.cursor()
    cur.execute("SELECT customer_id FROM feature_store.customer_features LIMIT 3")
    ids = [x[0] for x in cur.fetchall()]
    cur.close()
    conn.close()

    print("Демонстрация чтения признаков из online-хранилища:")
    for cid in ids:
        feats, source = get_online_features(cid, r)
        print(f"  Клиент {cid}: {feats}  [{source}]")

    # тайминг: 1000 повторных чтений из Redis
    import time
    t0 = time.perf_counter()
    for _ in range(1000):
        get_online_features(ids[0], r)
    dt = (time.perf_counter() - t0) / 1000 * 1000
    print(f"Среднее время чтения из online-хранилища: {dt:.3f} мс")


if __name__ == "__main__":
    if "demo" in sys.argv:
        demo()
    else:
        print(__doc__)
