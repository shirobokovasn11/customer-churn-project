"""Интеграционные тесты: feature_api + реальный Redis (docker-контейнер)."""
import redis
import pytest

import feature_store.feature_api as fa


@pytest.fixture()
def real_redis():
    r = redis.Redis(host="localhost", port=6379, decode_responses=True)
    r.flushdb()
    yield r
    r.flushdb()


class FakePgConn:
    """Фейковый PostgreSQL: Redis при этом настоящий."""
    def __init__(self, rows):
        self._rows = rows
    def cursor(self):
        rows = self._rows
        return type("C", (), {
            "execute": lambda s, q, p=None: None,
            "fetchall": lambda s: rows,
            "close": lambda s: None,
        })()
    def close(self):
        pass


def test_warmup_cache_real_redis(real_redis, monkeypatch):
    """Прогрев кэша: записи реально появляются в Redis-контейнере."""
    rows = [(1, "10", "27.36", "3", "2", "3", "0", "1", "0-12", "90.5"),
            (2, "30", "50.00", "1", "4", "2", "0", "0", "25-36", "90.5")]
    monkeypatch.setattr(fa.psycopg2, "connect", lambda **kw: FakePgConn(rows))
    fa.warmup_cache(real_redis)
    assert real_redis.smembers(fa.INDEX_KEY) == {"1", "2"}
    data = real_redis.hgetall(fa.KEY_PREFIX + "1")
    assert data["tenure_months"] == "10"
    assert data["cashback_per_order"] == "27.36"
    # TTL реально установлен на ключе
    assert real_redis.ttl(fa.KEY_PREFIX + "1") > 0


def test_get_online_features_real_redis_roundtrip(real_redis):
    """Запись в реальный Redis -> чтение тем же API (cache hit)."""
    real_redis.hset(fa.KEY_PREFIX + "5",
                    mapping={"tenure_months": "10", "usd_rub": "90.5"})
    feats, source = fa.get_online_features(5, real_redis)
    assert source == "redis"
    assert feats["tenure_months"] == "10"
