"""Интеграционные тесты: feature_api + реальный PostgreSQL (docker-контейнер)."""
import psycopg2
import pytest

import feature_store.feature_api as fa

TEST_PG = {
    "host": "localhost",
    "port": 15433,  # тестовый порт
    "dbname": "churn_test_db",  # тестовая база
    "user": "postgres",
    "password": "ghbrkflyfz22"
}

DDL = """
CREATE SCHEMA IF NOT EXISTS feature_store;
CREATE TABLE IF NOT EXISTS feature_store.customer_features (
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
    usd_rub numeric(12,4)
);
"""

@pytest.fixture()
def real_pg():
    conn = psycopg2.connect(**TEST_PG)
    cur = conn.cursor()
    cur.execute(DDL)
    cur.execute("TRUNCATE TABLE feature_store.customer_features;")
    conn.commit()
    yield conn
    cur.execute("TRUNCATE TABLE feature_store.customer_features;")
    conn.commit()
    cur.close()
    conn.close()

def test_fetch_from_postgres_real_db(real_pg, monkeypatch):
    """Чтение клиента из реального PostgreSQL, NULL -> пустая строка."""
    monkeypatch.setitem(fa.PG_CONFIG, "port", 15433)
    monkeypatch.setitem(fa.PG_CONFIG, "dbname", "churn_test_db")
    cur = real_pg.cursor()
    cur.execute("""
        INSERT INTO feature_store.customer_features
        (customer_id, tenure_months, cashback_per_order, usd_rub)
        VALUES (7, 10, 27.36, NULL);
    """)
    real_pg.commit()

    feats = fa.fetch_from_postgres(7)
    assert feats["tenure_months"] == "10"
    assert feats["usd_rub"] == ""  # NULL -> ""
    assert feats["cashback_per_order"] == "27.36"
    assert set(feats) == set(fa.FIELDS)

def test_fetch_from_postgres_missing_client(real_pg, monkeypatch):
    """Клиента нет в реальной базе -> None."""
    monkeypatch.setitem(fa.PG_CONFIG, "port", 15433)
    monkeypatch.setitem(fa.PG_CONFIG, "dbname", "churn_test_db")
    assert fa.fetch_from_postgres(424242) is None

def test_warmup_cache_real_postgres_to_fakeredis(real_pg, monkeypatch):
    """Полный путь: реальный PostgreSQL -> прогрев -> чтение через API."""
    monkeypatch.setitem(fa.PG_CONFIG, "port", 15433)
    monkeypatch.setitem(fa.PG_CONFIG, "dbname", "churn_test_db")
    cur = real_pg.cursor()
    cur.execute("""
        INSERT INTO feature_store.customer_features
        (customer_id, tenure_months, cashback_per_order, usd_rub)
        VALUES (1, 10, 27.36, 90.5), 
               (2, 30, 50.00, 90.5);
    """)
    real_pg.commit()

    import fakeredis
    r = fakeredis.FakeStrictRedis(decode_responses=True)
    r.flushdb()
    fa.warmup_cache(r)

    # Проверяем индекс
    assert r.smembers(fa.INDEX_KEY) == {"1", "2"}
    
    # Проверяем данные первого клиента
    data1 = r.hgetall(fa.KEY_PREFIX + "1")
    assert data1["tenure_months"] == "10"
    assert data1["cashback_per_order"] == "27.36"
    
    # Проверяем чтение через API
    feats, source = fa.get_online_features(2, r)
    assert source == "redis"
    assert feats["cashback_per_order"] == "50.00"
    assert feats["tenure_months"] == "30"
    
    # Проверяем, что все признаки на месте
    assert set(feats) == set(fa.FIELDS)


