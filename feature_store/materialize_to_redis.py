# -*- coding: utf-8 -*-
"""
БЛОК 4, п. 4.1 — Online-хранилище: материализация offline -> Redis.

Для каждого клиента создаётся hash-ключ churn:features:<id> с его
признаками (TTL 30 дней), плюс set-индекс churn:features:index со всеми
идентификаторами. Если сервер Redis недоступен, скрипт автоматически
переключается на fakeredis (in-memory) — демо работает без установки
сервера на Windows.

Запуск: python materialize_to_redis.py
"""
import sys
from decimal import Decimal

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
    "host": "localhost",
    "port": 5433,
    "dbname": "churn_db",
    "user": "postgres",
    "password": "ghbrkflyfz22",
}

KEY_PREFIX = "churn:features:"
INDEX_KEY = "churn:features:index"
TTL_SECONDS = 30 * 24 * 3600  # 30 дней

FIELDS = ["tenure_months", "cashback_per_order", "days_since_last_order",
          "order_count", "satisfaction_score", "complain",
          "is_dormant", "tenure_group", "usd_rub"]


def get_redis():
    """Настоящий Redis, а если он не поднят — fakeredis."""
    if redis is not None:
        try:
            r = redis.Redis(host="localhost", port=6379, decode_responses=True)
            r.ping()
            print("Redis: подключение установлено (localhost:6379)")
            return r
        except Exception:
            print("Redis-сервер недоступен на localhost:6379")
    if fakeredis is not None:
        print("FALLBACK: использую fakeredis (in-memory) — только для локальной демонстрации")
        return fakeredis.FakeStrictRedis(decode_responses=True)
    sys.exit("Не установлены redis и fakeredis: pip install redis fakeredis")


def to_str(v):
    if v is None:
        return ""
    return str(v)


def main():
    r = get_redis()

    conn = psycopg2.connect(**PG_CONFIG)
    cur = conn.cursor()
    cur.execute(f"SELECT customer_id, {', '.join(FIELDS)} "
                "FROM feature_store.customer_features")
    rows = cur.fetchall()
    cur.close()
    conn.close()

    if not rows:
        sys.exit("feature_store.customer_features пуста — сначала запустите etl_feature_store.py")

    pipe = r.pipeline()
    for row in rows:
        key = KEY_PREFIX + str(row[0])
        data = {f: to_str(v) for f, v in zip(FIELDS, row[1:])}
        pipe.hset(key, mapping=data)
        pipe.expire(key, TTL_SECONDS)
        pipe.sadd(INDEX_KEY, str(row[0]))
    pipe.expire(INDEX_KEY, TTL_SECONDS)
    pipe.execute()

    print(f"Материализовано клиентов в Redis: {len(rows)}")
    sample = str(rows[0][0])
    print(f"Проверка ключа {KEY_PREFIX}{sample}:")
    print("  " + str(r.hgetall(KEY_PREFIX + sample)))
    print("Готово: offline -> online материализация выполнена.")


if __name__ == "__main__":
    main()
