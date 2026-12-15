-- ============================================================
-- БЛОК 4, п. 4.1 — Feature Store: offline-хранилище признаков
-- Справочная версия DDL и SQL-функций (для чтения и защиты).
-- Рабочая версия создаётся автоматически скриптом etl_feature_store.py
-- База: churn_db (PostgreSQL, порт 5433)
--
-- Роли двух хранилищ:
--   OFFLINE (feature_store.customer_features, PostgreSQL)
--     — медленное, полное, хранит всю историю. Отсюда обучается модель,
--       отсюда делается прогноз по всей базе.
--   ONLINE (Redis, ключи churn:features:<id>)
--     — быстрое чтение признаков одного клиента за миллисекунды
--       в момент прогноза (вкладка «Прогноз»).
--
-- Примечание: здесь имена столбцов показаны в нижнем регистре.
-- Скрипт etl_feature_store.py при создании функций подставляет
-- фактический регистр столбцов слоя enriched (CamelCase/lowercase).
-- ============================================================

CREATE SCHEMA IF NOT EXISTS feature_store;

-- ------------------------------------------------------------
-- Таблица признаков: 1 строка = 1 клиент, 8 ключевых признаков
-- (по заданию требуется 5+, у нас 8)
-- ------------------------------------------------------------
CREATE TABLE IF NOT EXISTS feature_store.customer_features (
    customer_id            BIGINT PRIMARY KEY,   -- id клиента
    tenure_months          INTEGER,              -- срок сотрудничества, мес.
    cashback_per_order     NUMERIC(12,2),        -- кэшбэк на один заказ (вычисляемый)
    days_since_last_order  INTEGER,              -- дней с последнего заказа
    order_count            INTEGER,              -- число заказов за период
    satisfaction_score     INTEGER,              -- удовлетворённость, 1..5
    complain               SMALLINT,             -- была ли жалоба (0/1)
    is_dormant             SMALLINT,             -- «спящий»: > 7 дней без заказа
    tenure_group           TEXT,                 -- Новый / Средний / Давний
    churn                  SMALLINT,             -- целевая переменная (для справки)
    updated_at             TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_cf_dormant      ON feature_store.customer_features (is_dormant);
CREATE INDEX IF NOT EXISTS idx_cf_tenure_group ON feature_store.customer_features (tenure_group);
CREATE INDEX IF NOT EXISTS idx_cf_churn        ON feature_store.customer_features (churn);

-- ------------------------------------------------------------
-- Справочник внешних данных (заполняется web_scraping_enrich.py):
-- курс USD/RUB по дням — внешняя переменная для e-commerce
-- ------------------------------------------------------------
CREATE TABLE IF NOT EXISTS feature_store.exchange_rate (
    rate_date   DATE PRIMARY KEY,
    usd_rub     NUMERIC(10,4),
    updated_at  TIMESTAMPTZ DEFAULT now()
);

-- ============================================================
-- SQL-ФУНКЦИИ ДЛЯ ЗАПОЛНЕНИЯ ИСТОРИЧЕСКИХ ДАННЫХ
-- ============================================================

-- Полная (пере)загрузка истории: все клиенты из слоя enriched.
-- INSERT ... ON CONFLICT DO UPDATE = идемпотентность: скрипт можно
-- запускать сколько угодно раз, дублей не появится.
CREATE OR REPLACE FUNCTION feature_store.fill_history()
RETURNS BIGINT AS $$
DECLARE n BIGINT;
BEGIN
    INSERT INTO feature_store.customer_features
        (customer_id, tenure_months, cashback_per_order, days_since_last_order,
         order_count, satisfaction_score, complain, is_dormant, tenure_group, churn)
    SELECT
        e.customerid,
        e.tenure,
        CASE WHEN COALESCE(e.ordercount, 0) > 0
             THEN ROUND(e.cashbackamount::numeric / e.ordercount, 2)
             ELSE 0 END,
        e.daysincelastorder,
        e.ordercount,
        e.satisfactionscore,
        e.complain,
        e.isdormant,
        e.tenuregroup,
        e.churn
    FROM enriched.ecom_customers e
    ON CONFLICT (customer_id) DO UPDATE SET
        tenure_months         = EXCLUDED.tenure_months,
        cashback_per_order    = EXCLUDED.cashback_per_order,
        days_since_last_order = EXCLUDED.days_since_last_order,
        order_count           = EXCLUDED.order_count,
        satisfaction_score    = EXCLUDED.satisfaction_score,
        complain              = EXCLUDED.complain,
        is_dormant            = EXCLUDED.is_dormant,
        tenure_group          = EXCLUDED.tenure_group,
        churn                 = EXCLUDED.churn,
        updated_at            = now();
    GET DIAGNOSTICS n = ROW_COUNT;
    RETURN n;
END;
$$ LANGUAGE plpgsql;

-- Инкрементальное обновление одного клиента (например, после нового заказа)
CREATE OR REPLACE FUNCTION feature_store.refresh_customer_features(p_customer_id BIGINT)
RETURNS void AS $$
BEGIN
    DELETE FROM feature_store.customer_features WHERE customer_id = p_customer_id;
    INSERT INTO feature_store.customer_features
        (customer_id, tenure_months, cashback_per_order, days_since_last_order,
         order_count, satisfaction_score, complain, is_dormant, tenure_group, churn)
    SELECT
        e.customerid,
        e.tenure,
        CASE WHEN COALESCE(e.ordercount, 0) > 0
             THEN ROUND(e.cashbackamount::numeric / e.ordercount, 2)
             ELSE 0 END,
        e.daysincelastorder,
        e.ordercount,
        e.satisfactionscore,
        e.complain,
        e.isdormant,
        e.tenuregroup,
        e.churn
    FROM enriched.ecom_customers e
    WHERE e.customerid = p_customer_id;
END;
$$ LANGUAGE plpgsql;

-- Примеры использования:
--   SELECT feature_store.fill_history();                      -- пересобрать всех
--   SELECT feature_store.refresh_customer_features(12345);    -- обновить одного
--   SELECT tenure_group, COUNT(*) FROM feature_store.customer_features
--     GROUP BY 1 ORDER BY 2 DESC;                             -- проверка распределения
