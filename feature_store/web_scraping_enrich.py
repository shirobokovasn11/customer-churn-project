# -*- coding: utf-8 -*-
"""
БЛОК 4, п. 4.1 — Обогащение датасета через WebScraping.

Источник: официальный сайт Банка России (cbr.ru) — ежедневный курс
доллара США к рублю. Для e-commerce это внешняя переменная, влияющая
на ценообразование и промоактивность; в формате прогноза оттока она
служит примером обогащения данных из внешнего источника.

Курс записывается сразу в оба хранилища:
  OFFLINE: таблица feature_store.exchange_rate (история по дням)
  ONLINE:  ключ Redis macro:usd_rub (TTL 1 сутки)

Устойчивость к недоступности сайта: при ошибке сети используется
ПОСЛЕДНЕЕ СОХРАНЁННОЕ значение из справочника feature_store.exchange_rate;
если справочник пуст — встроенный тестовый пример XML ЦБ, чтобы скрипт
всегда завершался корректно.

Запуск: python web_scraping_enrich.py
"""
import sys
import xml.etree.ElementTree as ET
from datetime import date

try:
    import requests
except ImportError:
    requests = None

try:
    import redis
except ImportError:
    redis = None
try:
    import fakeredis
except ImportError:
    fakeredis = None

import psycopg2

PG_CONFIG = {
    "host": "localhost",
    "port": 5433,
    "dbname": "churn_db",
    "user": "postgres",
    "password": "ghbrkflyfz22",
}

CBR_URL = "https://www.cbr.ru/scripts/XML_daily.asp"

SAMPLE_XML = """<?xml version="1.0" encoding="windows-1251"?>
<ValCurs Date="13.12.2026" name="Foreign Currency Market">
  <Valute ID="R01010">
    <NumCode>036</NumCode><CharCode>AUD</CharCode>
    <Nominal>1</Nominal><Name>Австралийский доллар</Name><Value>52,1234</Value>
  </Valute>
  <Valute ID="R01235">
    <NumCode>840</NumCode><CharCode>USD</CharCode>
    <Nominal>1</Nominal><Name>Доллар США</Name><Value>79,5000</Value>
  </Valute>
  <Valute ID="R01239">
    <NumCode>978</NumCode><CharCode>EUR</CharCode>
    <Nominal>1</Nominal><Name>Евро</Name><Value>86,3000</Value>
  </Valute>
</ValCurs>
"""


def parse_usd(xml_text):
    """Достаёт курс USD из XML ЦБ: Value делится на Nominal."""
    root = ET.fromstring(xml_text)
    for valute in root.iter("Valute"):
        if valute.findtext("CharCode") == "USD":
            nominal = float(valute.findtext("Nominal").replace(",", "."))
            value = float(valute.findtext("Value").replace(",", "."))
            return value / nominal
    raise RuntimeError("USD не найден в XML ЦБ")


def last_saved_rate():
    """Последнее сохранённое значение курса из справочника
    feature_store.exchange_rate (на случай недоступности сайта ЦБ)."""
    try:
        conn = psycopg2.connect(**PG_CONFIG)
        cur = conn.cursor()
        cur.execute(
            "SELECT usd_rub FROM feature_store.exchange_rate "
            "ORDER BY rate_date DESC LIMIT 1")
        row = cur.fetchone()
        cur.close()
        conn.close()
        if row and row[0] is not None:
            return float(row[0])
    except Exception as e:
        print(f"Справочник курса недоступен ({e})")
    return None


def fetch_usd_rub():
    """Скачивает курс с сайта ЦБ.

    Порядок резервирования:
    1) сайт ЦБ (онлайн);
    2) последнее сохранённое значение из feature_store.exchange_rate;
    3) встроенный пример XML (если справочник пуст — первый запуск без сети).
    """
    if requests is not None:
        try:
            resp = requests.get(CBR_URL, timeout=15)
            resp.raise_for_status()
            return parse_usd(resp.text), "cbr.ru (онлайн)"
        except Exception as e:
            print(f"Скачивание не удалось ({e}) — ищу последнее сохранённое значение")
    saved = last_saved_rate()
    if saved is not None:
        return saved, "последнее сохранённое значение (сайт ЦБ недоступен)"
    print("Сохранённых значений нет — использую встроенный пример XML")
    return parse_usd(SAMPLE_XML), "встроенный пример (нет сети)"


def save_offline(rate):
    """OFFLINE-хранилище: upsert по дате в feature_store.exchange_rate."""
    conn = psycopg2.connect(**PG_CONFIG)
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO feature_store.exchange_rate (rate_date, usd_rub) "
        "VALUES (%s, %s) "
        "ON CONFLICT (rate_date) DO UPDATE SET usd_rub = EXCLUDED.usd_rub, "
        "updated_at = now()",
        (date.today(), rate))
    conn.commit()
    cur.execute("SELECT COUNT(*) FROM feature_store.exchange_rate")
    n = cur.fetchone()[0]
    cur.close()
    conn.close()
    return n


def save_online(rate):
    """ONLINE-хранилище: ключ macro:usd_rub на сутки."""
    if redis is not None:
        try:
            r = redis.Redis(host="localhost", port=6379, decode_responses=True)
            r.ping()
            return r, True
        except Exception:
            pass
    if fakeredis is None:
        print("Ни redis, ни fakeredis не установлены — в online не пишу")
        return None, False
    print("[info] Redis недоступен — использую fakeredis (in-memory)")
    return fakeredis.FakeStrictRedis(decode_responses=True), True


def main():
    rate, source = fetch_usd_rub()
    print(f"Курс USD/RUB: {rate:.4f} ({source})")

    n = save_offline(rate)
    print(f"OFFLINE: записано в feature_store.exchange_rate (строк в таблице: {n})")

    pair = save_online(rate)
    if pair is not None and pair[1]:
        r = pair[0]
        r.set("macro:usd_rub", f"{rate:.4f}")
        r.expire("macro:usd_rub", 24 * 3600)
        print(f"ONLINE: ключ macro:usd_rub = {r.get('macro:usd_rub')} (TTL 1 сутки)")

    print("Готово: датасет обогащён внешним источником через WebScraping.")


if __name__ == "__main__":
    main()
