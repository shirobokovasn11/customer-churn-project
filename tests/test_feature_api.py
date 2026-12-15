"""Тесты online-API чтения признаков из Redis (блок 4.1)."""
import fakeredis
import pytest

import feature_store.feature_api as fa


@pytest.fixture()
def r():
    """Чистый in-memory Redis для каждого теста."""
    return fakeredis.FakeStrictRedis(decode_responses=True)


class FakePgCursor:
    def __init__(self, rows):
        self._rows = rows
    def execute(self, query, params=None):
        pass
    def fetchall(self):
        return self._rows
    def fetchone(self):
        return self._rows[0] if self._rows else None
    def close(self):
        pass


class FakePgConn:
    def __init__(self, rows):
        self._rows = rows
    def cursor(self):
        return FakePgCursor(self._rows)
    def close(self):
        pass


def test_get_redis_fallback_fakeredis(monkeypatch):
    """Если настоящий Redis недоступен — get_redis возвращает fakeredis."""
    monkeypatch.setattr(fa, "redis", None)
    client = fa.get_redis()
    assert client is not None
    client.set("check", "1")
    assert client.get("check") == "1"


def test_fetch_from_postgres_maps_values(monkeypatch):
    """fetch_from_postgres превращает строку БД в словарь; NULL -> пустая строка."""
    row = (7, "10", "27.36", "3", "2", "3", "0", "1", "0-12", None)
    monkeypatch.setattr(fa.psycopg2, "connect",
                        lambda **kw: FakePgConn([row]))
    feats = fa.fetch_from_postgres(7)
    assert feats["tenure_months"] == "10"
    assert feats["usd_rub"] == ""          # NULL превратился в ""
    assert set(feats) == set(fa.FIELDS)    # ключи = имена признаков


def test_warmup_cache_fills_redis(r, monkeypatch):
    """warmup_cache наполняет пустой Redis всеми клиентами из PostgreSQL."""
    rows = [(1, "10", "27.36", "3", "2", "3", "0", "1", "0-12", "90.5"),
            (2, "30", "50.00", "1", "4", "2", "0", "0", "25-36", "90.5")]
    monkeypatch.setattr(fa.psycopg2, "connect", lambda **kw: FakePgConn(rows))
    fa.warmup_cache(r)
    assert r.smembers(fa.INDEX_KEY) == {"1", "2"}
    data = r.hgetall(fa.KEY_PREFIX + "1")
    assert data["tenure_months"] == "10"
    assert data["cashback_per_order"] == "27.36"


def test_warmup_cache_skips_if_filled(r, monkeypatch):
    """Если кэш уже наполнен (есть индекс) — обращения к PostgreSQL не будет."""
    r.sadd(fa.INDEX_KEY, "1")

    def fail_connect(**kw):
        raise AssertionError("База не должна вызываться при наполненном кэше")

    monkeypatch.setattr(fa.psycopg2, "connect", fail_connect)
    fa.warmup_cache(r)  # не упадёт — кэш уже есть


def test_get_online_features_redis_hit(r):
    """Есть данные в Redis — источник 'redis', PostgreSQL не нужен."""
    r.hset(fa.KEY_PREFIX + "5", mapping={"tenure_months": "10"})
    feats, source = fa.get_online_features(5, r)
    assert source == "redis"
    assert feats["tenure_months"] == "10"


def test_get_online_features_cache_miss_then_hit(r, monkeypatch):
    """Промах кэша: читаем из PostgreSQL, греем кэш, повтор — уже из Redis."""
    monkeypatch.setattr(fa, "fetch_from_postgres",
                        lambda cid: {"tenure_months": "30"})
    feats, source = fa.get_online_features(9, r)
    assert source == "postgres (прогрев кэша)"
    assert feats["tenure_months"] == "30"
    assert "9" in r.smembers(fa.INDEX_KEY)
    feats2, source2 = fa.get_online_features(9, r)
    assert source2 == "redis"


def test_get_online_features_not_found(r, monkeypatch):
    """Клиента нет ни в Redis, ни в PostgreSQL — (None, 'not_found')."""
    monkeypatch.setattr(fa, "fetch_from_postgres", lambda cid: None)
    feats, source = fa.get_online_features(999, r)
    assert feats is None
    assert source == "not_found"
