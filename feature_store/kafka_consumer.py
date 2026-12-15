# -*- coding: utf-8 -*-
"""
kafka_consumer.py — Consumer для п. 4.2: модель распределённых потребителей.

Критерии п. 4.2, закрываемые этим скриптом:
- распределённые потребители с идентификатором группы: group_id='feature_store_group'.
  Запустите несколько экземпляров скрипта (два окна терминала) — Kafka
  распределит партиции между экземплярами, в логах видно перераспределение;
- полный контроль атомарности: enable_auto_commit=False; смещение фиксируется
  ТОЛЬКО после успешной записи в хранилища (Redis + журнал в PostgreSQL).
  При сбое смещение не фиксируется — сообщение будет обработано повторно
  (семантика at-least-once: данные не теряются).
"""
import json

import psycopg
from kafka import KafkaConsumer, ConsumerRebalanceListener, TopicPartition

# ---- Параметры подключения: скопируйте из feature_store.py ----
DB_CONFIG = {
    "dbname": "churn_db",
    "user": "postgres",
    "password": "ghbrkflyfz22",
    "host": "localhost",
    "port": 5433,
}

TOPIC = "churn.features"
GROUP = "feature_store_group"
TTL_DAYS = 30

# --- Redis: реальный сервер, при недоступности — fakeredis (как в feature_api.py) ---
try:
    import redis
    r = redis.Redis(host="localhost", port=6379, decode_responses=True)
    r.ping()
    REDIS_MODE = "redis"
except Exception:
    import fakeredis
    r = fakeredis.FakeStrictRedis(decode_responses=True)
    REDIS_MODE = "fakeredis"


def ensure_log_table(pg):
    pg.execute("""
        CREATE TABLE IF NOT EXISTS feature_store.stream_log (
            id              bigserial PRIMARY KEY,
            customer_id     bigint      NOT NULL,
            kafka_partition int,
            kafka_offset    bigint,
            processed_at    timestamptz DEFAULT now()
        )
    """)
    pg.commit()


def process(msg, pg):
    """Обработка одного сообщения: запись в Redis + журнал. Ниже — только commit."""
    rec = msg.value
    cid = rec["customer_id"]
    key = f"churn:features:{cid}"

    # 1) online-хранилище (9 признаков, как в материализации 4.1)
    r.hset(key, mapping={k: str(v) for k, v in rec.items() if k != "customer_id"})
    r.expire(key, TTL_DAYS * 24 * 3600)

    # 2) журнал обработки в PostgreSQL (доказательство, что запись успешна)
    pg.execute(
        "INSERT INTO feature_store.stream_log "
        "(customer_id, kafka_partition, kafka_offset) VALUES (%s, %s, %s)",
        (cid, msg.partition, msg.offset),
    )
    pg.commit()
    print(f"  [партиция {msg.partition}, offset {msg.offset}] клиент {cid} "
          f"-> redis: OK, журнал: OK [{REDIS_MODE}]", flush=True)


class LoggingListener(ConsumerRebalanceListener):
    def on_partitions_assigned(self, partitions):
        info = [(p.topic, p.partition) for p in partitions]
        print(f"[экземпляр] назначены партиции: {info}", flush=True)

    def on_partitions_revoked(self, partitions):
        print("[экземпляр] партиции отозваны (rebalance)", flush=True)


def main():
    consumer = KafkaConsumer(
        bootstrap_servers="localhost:9092",
        group_id=GROUP,                  # распределённая группа потребителей
        auto_offset_reset="earliest",    # с самого начала, если смещений ещё нет
        enable_auto_commit=False,        # атомарность: только ручное подтверждение
        value_deserializer=lambda m: json.loads(m.decode("utf-8")),
    )
    consumer.subscribe([TOPIC], listener=LoggingListener())

    total = 0
    print(f"Consumer запущен: топик {TOPIC}, группа '{GROUP}', "
          f"Redis: {REDIS_MODE}. Остановка — Ctrl+C.", flush=True)

    with psycopg.connect(**DB_CONFIG) as pg:
        ensure_log_table(pg)
        while True:
            batch = consumer.poll(timeout_ms=1000, max_records=200)
            if not batch:
                continue
            batch_ok = True
            for tp, messages in batch.items():
                for msg in messages:
                    try:
                        process(msg, pg)
                        total += 1
                    except Exception as ex:
                        # Сбой: смещение НЕ фиксируем, возвращаемся к этому сообщению
                        batch_ok = False
                        print(f"[СБОЙ] партиция {msg.partition}, offset {msg.offset}: "
                              f"{ex} — сообщение будет обработано повторно", flush=True)
                        consumer.seek(TopicPartition(msg.topic, msg.partition),
                                      msg.offset)
                        break
            if batch_ok:
                consumer.commit()   # смещение — только после успешной записи
                print(f"[commit] смещения зафиксированы после записи "
                      f"(обработано всего: {total})", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Consumer остановлен.", flush=True)

