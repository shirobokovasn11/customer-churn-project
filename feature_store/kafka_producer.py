# -*- coding: utf-8 -*-
"""
kafka_producer.py — Producer для п. 4.2: отправка признаков клиентов в Kafka.

Критерии п. 4.2, закрываемые этим скриптом:
- маршрутизация сообщений: ключ = CustomerID -> один клиент всегда попадает
  в одну и ту же партицию топика (порядок событий клиента сохраняется);
- асинхронная отправка: producer.send() не блокирует цикл — сообщения летят
  пакетами, результат подтверждается через колбэки; producer.flush() в конце
  дожидается подтверждений;
- повторы: acks='all' (брокер подтверждает запись на все реплики),
  enable_idempotence=True (повтор не создаёт дублей), retries=5.
"""
import json

import psycopg
from kafka import KafkaProducer
from kafka.admin import KafkaAdminClient, NewTopic
from kafka.errors import TopicAlreadyExistsError

# ---- Параметры подключения: скопируйте из feature_store.py ----
DB_CONFIG = {
    "dbname": "churn_db",
    "user": "postgres",
    "password": "ghbrkflyfz22",
    "host": "localhost",
    "port": 5433,
}

TOPIC = "churn.features"
PARTITIONS = 3   # >= 2, чтобы несколько потребителей работали параллельно
LIMIT = 0        # 0 = все клиенты; для быстрой проверки поставьте, например, 100

SQL = """
SELECT customer_id, tenure_months, cashback_per_order, days_since_last_order,
       order_count, satisfaction_score, complain, is_dormant, tenure_group, usd_rub
FROM feature_store.customer_features
ORDER BY customer_id
"""


def main():
    # --- Проверка связи с Kafka (критерий «выполнить проверку работы») ---
    admin = KafkaAdminClient(bootstrap_servers="localhost:9092")
    print("Kafka доступна, топики:", sorted(admin.list_topics()), flush=True)
    try:
        admin.create_topics([NewTopic(name=TOPIC, num_partitions=PARTITIONS,
                                      replication_factor=1)])
        print(f"Топик {TOPIC} создан: {PARTITIONS} партиции", flush=True)
    except TopicAlreadyExistsError:
        print(f"Топик {TOPIC} уже существует", flush=True)
    admin.close()

    producer = KafkaProducer(
        bootstrap_servers="localhost:9092",
        acks="all",                    # подтверждение всех реплик
        retries=5,                     # повторы при сбое отправки
        enable_idempotence=True,       # повтор не создаёт дублей
        key_serializer=lambda k: k.encode("utf-8"),
        value_serializer=lambda v: json.dumps(v, ensure_ascii=False).encode("utf-8"),
    )

    stats = {"ok": 0, "fail": 0}

    def on_success(meta):
        stats["ok"] += 1

    def on_error(ex):
        stats["fail"] += 1
        print(f"[ошибка отправки] {ex}", flush=True)

    # --- Чтение среза признаков из offline-хранилища ---
    with psycopg.connect(**DB_CONFIG) as conn:
        cur = conn.cursor()
        cur.execute(SQL)
        cols = [d.name for d in cur.description]
        rows = cur.fetchall()
    print(f"Прочитано клиентов из offline-хранилища: {len(rows)}", flush=True)

    # --- Асинхронная отправка ---
    sent = 0
    for row in rows:
        rec = dict(zip(cols, row))
        rec = {k: (str(v) if hasattr(v, "quantize") else v) for k, v in rec.items()}
        cid = rec["customer_id"]
        producer.send(TOPIC, key=str(cid), value=rec) \
                .add_callback(on_success) \
                .add_errback(on_error)
        sent += 1
        if sent % 500 == 0:
            print(f"  отправлено {sent} сообщений...", flush=True)
        if LIMIT and sent >= LIMIT:
            break

    producer.flush()      # дожидаемся подтверждений всех отправок
    producer.close()
    print(f"Готово: отправлено {sent}; подтверждено брокером: {stats['ok']}; "
          f"ошибок: {stats['fail']}", flush=True)


if __name__ == "__main__":
    main()
