"""Тесты построения SQL для offline-хранилища признаков (блок 4.1)."""
from feature_store.etl_feature_store import (
    make_sql, make_rate_subquery, find_enriched, create_objects, WANT,
)
import pytest
import sys
import types
import feature_store.etl_feature_store as etl
from unittest.mock import patch, MagicMock


class FakeCursor:
    """Подделка курсора: возвращает заранее заданные строки."""
    def __init__(self, rows):
        self._rows = rows
    def execute(self, query, params=None):
        self._result = self._rows
    def fetchall(self):
        return self._result


# Столбцы enriched-слоя, которые ожидает функция make_sql
COLUMNS = [
    ("CustomerID", "bigint"),
    ("Tenure", "integer"),
    ("CashbackAmount", "numeric"),
    ("OrderCount", "integer"),
    ("DaySinceLastOrder", "integer"),
    ("SatisfactionScore", "integer"),
    ("Complain", "integer"),
    ("IsDormant", "integer"),
    ("TenureGroup", "text"),
    ("Churn", "integer"),
]


def test_make_sql_contains_all_columns():
    """make_sql строит SELECT со всеми целевыми алиасами."""
    cur = FakeCursor(COLUMNS)
    sql = make_sql(cur, "enriched", "ecom_customers")
    for alias in ("customer_id", "tenure_months", "cashback_per_order",
                  "days_since_last_order", "order_count", "satisfaction_score",
                  "complain", "is_dormant", "tenure_group", "churn"):
        assert alias in sql, f"нет алиаса {alias}"


def test_make_sql_with_rate_adds_usd_rub():
    """Если передан подзапрос курса, в SELECT появляется колонка usd_rub."""
    cur = FakeCursor(COLUMNS)
    sql = make_sql(cur, "enriched", "ecom_customers",
                   rate_expr="(SELECT 90.5)")
    assert "usd_rub" in sql
    assert "(SELECT 90.5)" in sql

def test_make_sql_without_rate_has_no_usd_rub():
    """Без подзапроса курса колонки usd_rub в SELECT быть не должно."""
    cur = FakeCursor(COLUMNS)
    sql = make_sql(cur, "enriched", "ecom_customers")
    assert "usd_rub" not in sql
    # Схема и таблица экранируются двойными кавычками
    assert '"enriched"."ecom_customers"' in sql


def test_make_sql_handles_mixed_case_names():
    """Реальные имена столбцов (любой регистр) попадают в SQL в кавычках."""
    dirty = [
        ("CustomerID", "bigint"),
        ("Tenure", "integer"),
        ("CashbackAmount", "double precision"),
        ("OrderCount", "integer"),
        ("DaySinceLastOrder", "integer"),
        ("SatisfactionScore", "integer"),
        ("Complain", "integer"),
        ("IsDormant", "integer"),
        ("TenureGroup", "character varying"),
        ("Churn", "integer"),
    ]
    sql = make_sql(FakeCursor(dirty), "enriched", "ecom_customers")
    # Имена берутся фактические и экранируются кавычками
    assert '"CustomerID"' in sql
    assert '"TenureGroup"' in sql
    # Числовой тип (double precision) приводится через CAST, текстовый — через TRIM
    assert '::numeric' in sql
    assert 'NULLIF(TRIM("TenureGroup"), \'\')' in sql


class FakeSchemaCursor:
    """Подделка курсора для make_rate_subquery: имитирует information_schema."""

    def __init__(self, cols):
        self._cols = cols

    def execute(self, query, params=None):
        self._result = self._cols

    def fetchall(self):
        return self._result


def test_make_rate_subquery():
    """Из справочника с датой и курсом строится подзапрос с ORDER BY date DESC."""
    cur = FakeSchemaCursor([("rate_date", "date"), ("usd_rate", "numeric")])
    sub = make_rate_subquery(cur)
    assert sub is not None
    assert '"usd_rate"' in sub
    assert 'ORDER BY "rate_date" DESC' in sub
    assert "LIMIT 1" in sub


def test_make_rate_subquery_empty_returns_none():
    """Пустой справочник или справочник без числового столбца — возвращается None."""
    assert make_rate_subquery(FakeSchemaCursor([])) is None
    assert make_rate_subquery(FakeSchemaCursor([("name_only", "text")])) is None


class FakeDbCursor:
    """Имитация курсора information_schema для find_enriched:
    первый запрос возвращает список таблиц, повторные — столбцы таблицы."""
    def __init__(self, tables, columns_by_table):
        self._tables = tables
        self._columns = columns_by_table
        self._last_params = None

    def execute(self, query, params=None):
        self._last_params = params

    def fetchall(self):
        if self._last_params is None:
            return self._tables
        schema, table = self._last_params
        return [(c,) for c in self._columns.get((schema, table), [])]


COLS_FULL = ["customerid", "tenure", "cashbackamount", "ordercount",
             "daysincelastorder", "satisfactionscore", "complain",
             "isdormant", "tenuregroup", "churn"]


def test_find_enriched_finds_table():
    """find_enriched находит таблицу, где есть все нужные столбцы."""
    tables = [("enriched", "ecom_customers"), ("public", "other")]
    cols = {("enriched", "ecom_customers"): COLS_FULL,
            ("public", "other"): ["id", "name"]}
    cur = FakeDbCursor(tables, cols)
    assert find_enriched(cur) == ("enriched", "ecom_customers")


def test_find_enriched_skips_incomplete():
    """Таблица без части признаков (нет churn) пропускается, находится полная."""
    tables = [("raw", "orders"), ("enriched", "ecom_customers")]
    cols = {("raw", "orders"): COLS_FULL[:-1],
            ("enriched", "ecom_customers"): COLS_FULL}
    cur = FakeDbCursor(tables, cols)
    assert find_enriched(cur) == ("enriched", "ecom_customers")


def test_find_enriched_returns_none():
    """Если ни одна таблица не содержит все признаки — (None, None)."""
    cur = FakeDbCursor([("public", "x")], {("public", "x"): ["a", "b"]})
    assert find_enriched(cur) == (None, None)


def test_make_rate_subquery_fallback_numeric():
    """Нет столбца с 'rate'/'usd' в имени — берётся первый числовой; дата — для сортировки."""
    cur = FakeSchemaCursor([("note", "text"), ("amount", "numeric"),
                            ("ts", "timestamp")])
    sub = make_rate_subquery(cur)
    assert '"amount"' in sub
    assert 'ORDER BY "ts" DESC' in sub
    assert "LIMIT 1" in sub


def test_make_rate_subquery_order_by_id():
    """Если из сортировочных столбцов есть только id — сортировка по id."""
    cur = FakeSchemaCursor([("exchange", "double precision"), ("id", "bigint")])
    sub = make_rate_subquery(cur)
    assert 'ORDER BY "id" DESC' in sub


class RecordingCursor:
    """Курсор-записыватель: сохраняет все выполненные SQL-запросы."""
    def __init__(self):
        self.queries = []

    def execute(self, query, params=None):
        self.queries.append(query)

    def fetchall(self):
        return []


def test_create_objects_with_rate():
    """create_objects создаёт таблицу и обе функции; при with_rate обновляет usd_rub."""
    cur = RecordingCursor()
    create_objects(cur, "SELECT 1", with_rate=True)
    joined = "\n".join(cur.queries)
    assert "CREATE TABLE IF NOT EXISTS feature_store.customer_features" in joined
    assert "CREATE OR REPLACE FUNCTION feature_store.fill_history()" in joined
    assert ("CREATE OR REPLACE FUNCTION "
            "feature_store.refresh_customer_features(p_id bigint)") in joined
    assert "EXCLUDED.usd_rub" in joined


def test_create_objects_without_rate():
    """Без with_rate функции не трогают колонку usd_rub."""
    cur = RecordingCursor()
    create_objects(cur, "SELECT 1", with_rate=False)
    joined = "\n".join(cur.queries)
    assert "EXCLUDED.usd_rub" not in joined

# ---------- Заглушки для тестирования main() ----------

COLS_REAL = [
    ("CustomerID", "bigint"), ("Tenure", "integer"),
    ("CashbackAmount", "numeric"), ("OrderCount", "integer"),
    ("DaySinceLastOrder", "integer"), ("SatisfactionScore", "integer"),
    ("Complain", "integer"), ("IsDormant", "integer"),
    ("TenureGroup", "character varying"), ("Churn", "integer"),
]


class ScriptedCursor:
    """Курсор, раздающий ответы в зависимости от выполненного SQL:
    имитирует information_schema и SQL-функции feature_store."""
    def __init__(self, tables, cols_map):
        self._tables = tables
        self._cols = cols_map
        self._last = None
        self._params = None
        self.queries = []

    def execute(self, query, params=None):
        self._last = query
        self._params = params
        self.queries.append(query)

    def fetchall(self):
        q = self._last
        if "exchange_rate" in q:                       # make_rate_subquery
            return [("rate_date", "date"), ("usd_rate", "numeric")]
        if "lower(column_name)" in q:                  # find_enriched: имена уже в lower
            return [(c[0].lower(),)
                    for c in self._cols.get(tuple(self._params), [])]
        if "table_schema, table_name" in q:            # список таблиц
            return self._tables
        if "information_schema.columns" in q:          # make_sql: имя + тип
            return self._cols.get(tuple(self._params), [])
        return []

    def fetchone(self):
        q = self._last
        if "refresh_customer_features" in q:
            return (1,)
        if "fill_history" in q:
            return (42,)
        if "count(*)" in q:
            return (100, 30, 20)
        if "min(usd_rub)" in q:
            return (89.9, 90.1)
        if "usd_rate" in q:
            return (90.0,)
        if "LIMIT 1" in q:
            return (101,)
        return (90.0,)

    def close(self):
        pass


class FakeConn:
    def __init__(self, cur=None):
        self.autocommit = False
        self._cur = cur
    def cursor(self):
        return self._cur
    def commit(self):
        pass
    def close(self):
        pass


def test_make_sql_text_column_cast():
    """Числовой признак с текстовым типом в БД чистится через NULLIF(TRIM(...)) (строка 112)."""
    dirty = [("CustomerID", "bigint"), ("Tenure", "character varying"),
             ("CashbackAmount", "numeric"), ("OrderCount", "integer"),
             ("DaySinceLastOrder", "integer"), ("SatisfactionScore", "integer"),
             ("Complain", "integer"), ("IsDormant", "integer"),
             ("TenureGroup", "text"), ("Churn", "integer")]
    sql = make_sql(FakeCursor(dirty), "enriched", "ecom_customers")
    assert 'NULLIF(TRIM("Tenure"), \'\')::int' in sql


def test_main_success_flow(monkeypatch):
    """main() проходит весь путь: enriched найден, курс есть, функции созданы,
    fill_history вернула 42 строки, демо-обновление отработало (строки 243-303)."""
    class FakePsycopg:
        class OperationalError(Exception):
            pass
        @staticmethod
        def connect(**kwargs):
            return FakeConn(ScriptedCursor(
                tables=[("enriched", "ecom_customers"), ("public", "other")],
                cols_map={("enriched", "ecom_customers"): COLS_REAL}))
    monkeypatch.setattr(etl, "psycopg", FakePsycopg)
    etl.main()  # дошёл до конца без исключений — путь пройден


def test_main_connection_error_diag_ok(monkeypatch):
    """churn_db недоступна, но пароль верный — диагностика советует проверить имя базы,
    затем sys.exit(1) (строки 230-242)."""
    calls = []

    class FakePsycopg:
        class OperationalError(Exception):
            pass
        @classmethod
        def connect(cls, **kwargs):
            calls.append(kwargs.get("dbname"))
            if kwargs.get("dbname") == "churn_db":
                raise cls.OperationalError("FATAL: database churn_db does not exist")
            return types.SimpleNamespace(close=lambda: None)

    monkeypatch.setattr(etl, "psycopg", FakePsycopg)
    with pytest.raises(SystemExit) as exc:
        etl.main()
    assert exc.value.code == 1
    assert calls == ["churn_db", "postgres"]  # база postgres опробована


def test_main_connection_error_total_fail(monkeypatch):
    """Не подключается ни к churn_db, ни к postgres — вывод про пароль/службу, sys.exit(1)
    (строки 239-241)."""
    class FakePsycopgDead:
        class OperationalError(Exception):
            pass
        @classmethod
        def connect(cls, **kwargs):
            raise cls.OperationalError("connection refused")

    monkeypatch.setattr(etl, "psycopg", FakePsycopgDead)
    with pytest.raises(SystemExit) as exc:
        etl.main()
    assert exc.value.code == 1


def test_main_no_enriched_table(monkeypatch):
    """В базе нет таблицы со всеми признаками — печать списка таблиц и sys.exit(1)
    (строки 248-255)."""
    class FakePsycopgNoTable:
        class OperationalError(Exception):
            pass
        @staticmethod
        def connect(**kwargs):
            return FakeConn(ScriptedCursor(
                tables=[("public", "other")],
                cols_map={("public", "other"): [("id", "bigint"), ("name", "text")]}))

    monkeypatch.setattr(etl, "psycopg", FakePsycopgNoTable)
    with pytest.raises(SystemExit) as exc:
        etl.main()
    assert exc.value.code == 1


def test_psycopg_missing_exits():
    """Если драйвер psycopg не установлен — модуль завершается с подсказкой
    (строки 15-16). Через перезагрузку модуля с заблокированным импортом."""
    import importlib
    saved = sys.modules.get("psycopg")
    sys.modules["psycopg"] = None  # import psycopg -> ImportError
    try:
        with pytest.raises(SystemExit) as exc:
            importlib.reload(etl)
        assert "psycopg[binary]" in str(exc.value.code)
    finally:
        if saved is not None:
            sys.modules["psycopg"] = saved
    importlib.reload(etl)  # вернуть модуль в рабочее состояние

