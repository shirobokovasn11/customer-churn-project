# -*- coding: utf-8 -*-
# Хранилище данных проекта "Отток клиентов".
# Слои: raw -> cleaned -> enriched -> features. EDA выполняется по сырым данным (типизация на лету).
# Запуск: python -m streamlit run app_layers.py
import glob
import io
import os
import traceback
import warnings
from datetime import date

import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore", category=UserWarning)

try:
    import psycopg
    PSYCOPG_OK = True
except Exception:
    PSYCOPG_OK = False

DB_HOST = os.environ.get("DB_HOST", "localhost")
DB_PORT = int(os.environ.get("DB_PORT", 5433))
DB_NAME = os.environ.get("DB_NAME", "churn_db")
DB_USER = os.environ.get("DB_USER", "postgres")
DB_PASSWORD = os.environ.get("DB_PASSWORD", "ghbrkflyfz22")

CONNECT_TIMEOUT = 5
TARGET = "Churn"
ID_COLS = {"id", "customerid"}

# === FEATURE STORE (Блок 4.1): online-хранилище признаков ===
try:
    from feature_store.feature_api import (get_online_features,
                                           get_redis as fs_get_redis,
                                           KEY_PREFIX as FS_KEY_PREFIX,
                                           INDEX_KEY as FS_INDEX_KEY)
    FS_OK = True
except Exception as _e:
    FS_OK = False
    FS_IMPORT_ERROR = f"{type(_e).__name__}: {_e}"


@st.cache_resource(show_spinner=False)
def fs_redis():
    # Один объект Redis на всё время работы приложения (иначе fakeredis
    # пересоздавался бы на каждом обновлении страницы и кэш был бы пустым)
    return fs_get_redis()


def fs_warmup_all(r):
    # Прогрев: переливаем все признаки из offline-хранилища в Redis
    # (то же, что делает materialize_to_redis.py)
    fields = ["tenure_months", "cashback_per_order", "days_since_last_order",
              "order_count", "satisfaction_score", "complain", "is_dormant",
              "tenure_group"]
    with psycopg.connect(host=DB_HOST, port=DB_PORT, dbname=DB_NAME, user=DB_USER,
                         password=DB_PASSWORD, connect_timeout=CONNECT_TIMEOUT) as conn:
        cur = conn.cursor()
        cur.execute("SELECT customer_id, " + ", ".join(fields) +
                    " FROM feature_store.customer_features ORDER BY customer_id")
        rows = cur.fetchall()
        cur.close()
    pipe = r.pipeline()
    for row in rows:
        data = {f: ("" if v is None else str(v)) for f, v in zip(fields, row[1:])}
        pipe.hset(FS_KEY_PREFIX + str(row[0]), mapping=data)
        pipe.sadd(FS_INDEX_KEY, str(row[0]))
    pipe.execute()
    return len(rows)



# === PURE ===
def coerce_types(df):
    # Приведение типов НА ЛЕТУ: слой raw в базе не изменяется.
    out = df.copy()
    for col in out.columns:
        s = out[col]
        if not pd.api.types.is_numeric_dtype(s):
            t = s.astype(str).str.strip()
            t = t.replace(["", "nan", "None", "null", "NA", "N/A", "-"], np.nan)
            as_num = pd.to_numeric(t, errors="coerce")
            non_empty = int(t.notna().sum())
            if non_empty and as_num.notna().sum() / non_empty >= 0.95:
                out[col] = as_num
            else:
                out[col] = t
    if TARGET in out.columns:
        ch = out[TARGET]
        if ch.dtype == object:
            mapped = ch.astype(str).str.strip().str.lower().map(
                {"yes": 1, "no": 0, "да": 1, "нет": 0, "true": 1, "false": 0, "1": 1, "0": 0})
            if mapped.notna().all():
                out[TARGET] = mapped
            else:
                out[TARGET] = pd.to_numeric(ch, errors="coerce")
        else:
            out[TARGET] = pd.to_numeric(ch, errors="coerce")
    return out


def split_columns(df):
    # Категориальные: текстовые И числовые коды с <= 6 уникальными значениями.
    num_cols, cat_cols = [], []
    for col in df.columns:
        if col.lower() in ID_COLS or col == TARGET:
            continue
        s = df[col].dropna()
        if s.empty:
            cat_cols.append(col)
        elif not pd.api.types.is_numeric_dtype(s):
            cat_cols.append(col)
        elif s.nunique() <= 6:
            cat_cols.append(col)
        else:
            num_cols.append(col)
    return num_cols, cat_cols


@st.cache_data(ttl=600, show_spinner=False)
def compute_eda(df_raw):
    # Считает ВСЕ шесть блоков сразу. Ошибки не глотаются: печатаются в консоль
    # и возвращаются в res["errors"], чтобы блок на экране не исчезал молча.
    res = {"errors": {}}
    try:
        df = coerce_types(df_raw)
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        res["errors"]["Типизация"] = msg
        print("ОШИБКА ТИПИЗАЦИИ:", msg)
        traceback.print_exc()
        df = df_raw.copy()
    num_cols, cat_cols = split_columns(df)
    res["num_cols"], res["cat_cols"] = num_cols, cat_cols

    # 1. Структура датасета
    try:
        rows = []
        for col in df.columns:
            s = df[col]
            rows.append({
                "Столбец": col,
                "Тип в raw": str(df_raw[col].dtype),
                "Тип после приведения": str(s.dtype),
                "Заполнено": int(s.notna().sum()),
                "Пропусков": int(s.isna().sum()),
                "Уникальных значений": int(s.nunique(dropna=True)),
            })
        res["structure"] = pd.DataFrame(rows)
    except Exception as e:
        res["errors"]["1. Структура"] = f"{type(e).__name__}: {e}"
        print("ОШИБКА БЛОКА 1:", e)
        traceback.print_exc()

    # 2. Статистика числовых признаков
    try:
        if num_cols:
            res["num_stats"] = df[num_cols].apply(pd.to_numeric, errors="coerce").describe().T.round(2)
        else:
            res["num_stats"] = pd.DataFrame({"Инфо": ["Числовых признаков не найдено"]})
    except Exception as e:
        res["errors"]["2. Числовые"] = f"{type(e).__name__}: {e}"
        print("ОШИБКА БЛОКА 2:", e)
        traceback.print_exc()

    # 3. Статистика категориальных признаков
    try:
        ch = pd.to_numeric(df[TARGET], errors="coerce") if TARGET in df.columns else None
        rows = []
        for col in cat_cols:
            s = df[col].dropna()
            if s.empty:
                continue
            vc = s.astype(str).value_counts()
            top3 = "; ".join(f"{k} — {v / len(s) * 100:.1f}%" for k, v in vc.head(3).items())
            row = {"Признак": col, "Категорий": int(s.nunique()), "Топ-3 значения": top3}
            if ch is not None:
                tmp = pd.DataFrame({"grp": df[col], "ch": ch}).dropna()
                if len(tmp):
                    rates = tmp.groupby("grp")["ch"].mean().sort_values()
                    if len(rates):
                        row["Отток (мин)"] = f"{rates.index[0]}: {rates.iloc[0] * 100:.1f}%"
                        row["Отток (макс)"] = f"{rates.index[-1]}: {rates.iloc[-1] * 100:.1f}%"
            rows.append(row)
        res["cat_stats"] = pd.DataFrame(rows) if rows else pd.DataFrame({"Инфо": ["Категориальных признаков не найдено"]})
    except Exception as e:
        res["errors"]["3. Категориальные"] = f"{type(e).__name__}: {e}"
        print("ОШИБКА БЛОКА 3:", e)
        traceback.print_exc()

    # 4. Корреляции с целевой переменной
    try:
        if num_cols and TARGET in df.columns:
            target = pd.to_numeric(df[TARGET], errors="coerce")
            nums = df[num_cols].apply(pd.to_numeric, errors="coerce")
            corr = nums.corrwith(target).dropna()
            corr = corr.reindex(corr.abs().sort_values(ascending=False).index).round(3)
            res["corr"] = corr.rename("Корреляция с Churn").to_frame()
        else:
            res["corr"] = None
    except Exception as e:
        res["errors"]["4. Корреляции"] = f"{type(e).__name__}: {e}"
        print("ОШИБКА БЛОКА 4:", e)
        traceback.print_exc()

    # 5. Выбросы (метод IQR)
    try:
        rows = []
        for col in num_cols:
            s = pd.to_numeric(df[col], errors="coerce").dropna()
            if s.empty:
                continue
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            n_out = int(((s < low) | (s > high)).sum())
            rows.append({
                "Признак": col,
                "Q1": round(float(q1), 2),
                "Q3": round(float(q3), 2),
                "IQR": round(float(iqr), 2),
                "Граница снизу": round(float(low), 2),
                "Граница сверху": round(float(high), 2),
                "Выбросов": n_out,
                "Доля выбросов, %": round(n_out / len(s) * 100, 1),
            })
        res["outliers"] = pd.DataFrame(rows) if rows else pd.DataFrame({"Инфо": ["Числовых признаков не найдено"]})
    except Exception as e:
        res["errors"]["5. Выбросы"] = f"{type(e).__name__}: {e}"
        print("ОШИБКА БЛОКА 5:", e)
        traceback.print_exc()

    # 6. Сбалансированность целевой переменной
    try:
        if TARGET in df.columns:
            ch = pd.to_numeric(df[TARGET], errors="coerce").dropna()
            n0, n1 = int((ch == 0).sum()), int((ch == 1).sum())
            total = n0 + n1
            res["balance"] = {
                "Остались (0)": n0,
                "Ушли (1)": n1,
                "Доля оставшихся, %": round(n0 / total * 100, 1) if total else 0.0,
                "Доля ушедших, %": round(n1 / total * 100, 1) if total else 0.0,
                "Соотношение классов": (f"1 : {n0 / n1:.1f}" if n1 else "—"),
            }
        else:
            res["balance"] = None
    except Exception as e:
        res["errors"]["6. Баланс"] = f"{type(e).__name__}: {e}"
        print("ОШИБКА БЛОКА 6:", e)
        traceback.print_exc()

    return res
# === END PURE ===


def load_data():
    pg_error = None
    if PSYCOPG_OK:
        try:
            with psycopg.connect(host=DB_HOST, port=DB_PORT, dbname=DB_NAME, user=DB_USER,
                                 password=DB_PASSWORD, connect_timeout=CONNECT_TIMEOUT) as conn:
                cur = conn.cursor()
                cur.execute("SELECT table_schema, table_name FROM information_schema.tables "
                            "WHERE table_schema NOT IN ('pg_catalog', 'information_schema') ORDER BY 1, 2")
                rows = cur.fetchall()
                tables = ([f'"{s}"."{n}"' for s, n in rows if s == "raw"] +
                          [f'"{s}"."{n}"' for s, n in rows if s != "raw"])
                chosen = None
                for t in tables:
                    try:
                        head = pd.read_sql(f"SELECT * FROM {t} LIMIT 1", conn)
                    except Exception:
                        continue
                    if TARGET.lower() in [c.lower() for c in head.columns]:
                        chosen = t
                        break
                if chosen is None and tables:
                    chosen = tables[0]
                if chosen is not None:
                    df = pd.read_sql(f"SELECT * FROM {chosen}", conn)
                    return df, f"PostgreSQL: таблица {chosen}", None
        except Exception as e:
            pg_error = f"{type(e).__name__}: {e}"
            print("ОШИБКА ПОДКЛЮЧЕНИЯ К PG:", e)
    for path in sorted(glob.glob(os.path.join("data", "*.csv"))):
        try:
            return pd.read_csv(path), f"CSV: {path}", pg_error
        except Exception:
            continue
    return None, None, pg_error


@st.cache_data(ttl=600, show_spinner=False)
def load_data_cached():
    return load_data()


def build_txt_report(res, source):
    lines = ["ОТЧЁТ EDA — проект «Отток клиентов»", f"Источник: {source}",
             f"Дата: {date.today().isoformat()}", "=" * 60]
    sections = [
        ("1. СТРУКТУРА ДАТАСЕТА", res.get("structure")),
        ("2. СТАТИСТИКА ЧИСЛОВЫХ ПРИЗНАКОВ", res.get("num_stats")),
        ("3. СТАТИСТИКА КАТЕГОРИАЛЬНЫХ ПРИЗНАКОВ", res.get("cat_stats")),
        ("4. КОРРЕЛЯЦИИ С ЦЕЛЕВОЙ ПЕРЕМЕННОЙ", res.get("corr")),
        ("5. ВЫБРОСЫ (МЕТОД IQR)", res.get("outliers")),
    ]
    for title, obj in sections:
        lines.append("")
        lines.append(title)
        lines.append("-" * len(title))
        if obj is None or (hasattr(obj, "empty") and obj.empty):
            lines.append("(нет данных)")
        elif isinstance(obj, pd.DataFrame):
            lines.append(obj.to_string())
        else:
            lines.append(str(obj))
    lines.append("")
    lines.append("6. СБАЛАНСИРОВАННОСТЬ ЦЕЛЕВОЙ ПЕРЕМЕННОЙ")
    lines.append("-" * 40)
    b = res.get("balance")
    if b:
        for k, v in b.items():
            lines.append(f"{k}: {v}")
    else:
        lines.append("(нет данных)")
    return "\n".join(lines)


def build_sheets(res, df):
    sheets = {
        "1 Структура": res.get("structure"),
        "2 Числовые": res.get("num_stats"),
        "3 Категор": res.get("cat_stats"),
        "5 Выбросы": res.get("outliers"),
    }
    corr = res.get("corr")
    sheets["4 Корреляции"] = corr if corr is not None else pd.DataFrame({"Инфо": ["Нет данных"]})
    b = res.get("balance")
    sheets["6 Баланс"] = pd.Series(b, name="Значение").to_frame() if b else pd.DataFrame({"Инфо": ["Нет данных"]})
    sheets["Данные (первые 50)"] = df.head(50)
    return {k: v for k, v in sheets.items() if v is not None}


# === CLEAN PURE ===
SYNONYMS = {
    "PreferredLoginDevice": {"Phone": "Mobile Phone", "Mobile": "Mobile Phone"},
    "PreferedOrderCat": {"Mobile": "Mobile Phone"},
    "PreferredPaymentMode": {"CC": "Credit Card", "COD": "Cash on Delivery"},
}
CLEAN_NUM_COLS = ["Tenure", "WarehouseToHome", "HourSpendOnApp", "NumberOfAddress",
                  "OrderAmountHikeFromlastYear", "CouponUsed", "OrderCount",
                  "DaySinceLastOrder", "CashbackAmount"]
CLEAN_CAT_COLS = ["PreferredLoginDevice", "CityTier", "PreferredPaymentMode", "Gender",
                  "NumberOfDeviceRegistered", "PreferedOrderCat", "SatisfactionScore",
                  "MaritalStatus", "Complain"]
CLEAN_INT_COLS = {"Tenure", "HourSpendOnApp", "NumberOfAddress", "CouponUsed", "OrderCount"}
@st.cache_data(ttl=600, show_spinner=False)
def clean_data(df_raw):
    # Очистка на лету: слой raw не изменяется. Ошибки не глотаются:
    # печатаются в консоль и возвращаются в report["errors"].
    report = {"errors": {}}
    try:
        df = coerce_types(df_raw).copy()
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        report["errors"]["Приведение типов"] = msg
        print("ОШИБКА ОЧИСТКИ (типы):", msg)
        traceback.print_exc()
        return df_raw.copy(), report

    try:
        rows_before = len(df)
        report["rows_before"] = rows_before

        # 1. Дубликаты по CustomerID
        dup_removed = 0
        if "CustomerID" in df.columns:
            dup_removed = int(df.duplicated(subset=["CustomerID"]).sum())
            df = df.drop_duplicates(subset=["CustomerID"]).reset_index(drop=True)
        report["duplicates_removed"] = dup_removed

        # 2. Дубликаты по совпадению ВСЕХ признаков (устранение утечки Train/Test:
        #    одинаковые клиенты с разными id попадали и в Train, и в Test)
        feat_cols = [c for c in df.columns if c.lower() not in ID_COLS and c != TARGET]
        dup_feat = int(df.duplicated(subset=feat_cols).sum())
        df = df.drop_duplicates(subset=feat_cols, keep="first").reset_index(drop=True)
        report["duplicates_features_removed"] = dup_feat
        report["rows_after_dedup"] = len(df)

        # 2. Синонимы категорий
        syn_rows = []
        for col, mapping in SYNONYMS.items():
            if col not in df.columns:
                continue
            s = df[col].astype(str).str.strip()
            for k, v in mapping.items():
                n = int((s == k).sum())
                if n:
                    df[col] = df[col].replace({k: v})
                    syn_rows.append({"Столбец": col, "Замена": f"{k} → {v}", "Строк": n})
        report["synonyms"] = (pd.DataFrame(syn_rows) if syn_rows else
                              pd.DataFrame({"Инфо": ["Синонимы не найдены"]}))

        # 3. Пропуски: числовые — медиана, категориальные — мода
        miss_rows = []
        target_cols = CLEAN_NUM_COLS + CLEAN_CAT_COLS + ([TARGET] if TARGET in df.columns else [])
        for col in target_cols:
            if col not in df.columns:
                continue
            n_miss = int(df[col].isna().sum())
            if not n_miss:
                continue
            if col in CLEAN_NUM_COLS:
                df[col] = pd.to_numeric(df[col], errors="coerce")
                med = df[col].median()
                df[col] = df[col].fillna(med)
                miss_rows.append({"Признак": col, "Пропусков до": n_miss,
                                  "Чем заполнено": f"медиана = {med:g}"})
            else:
                modes = df[col].mode(dropna=True)
                fill = modes.iloc[0] if len(modes) else "Unknown"
                df[col] = df[col].fillna(fill)
                miss_rows.append({"Признак": col, "Пропусков до": n_miss,
                                  "Чем заполнено": f"мода = {fill}"})
        report["missing"] = (pd.DataFrame(miss_rows) if miss_rows else
                             pd.DataFrame({"Инфо": ["Пропусков в признаках нет"]}))
        report["missing_before_total"] = sum(int(r["Пропусков до"]) for r in miss_rows)
        check_cols = [c for c in CLEAN_NUM_COLS + CLEAN_CAT_COLS if c in df.columns]
        if TARGET in df.columns:
            check_cols.append(TARGET)
        report["missing_after_total"] = int(df[check_cols].isna().sum().sum())

        # 4. Выбросы: винзорирование по границам IQR
        out_rows = []
        for col in CLEAN_NUM_COLS:
            if col not in df.columns:
                continue
            s = pd.to_numeric(df[col], errors="coerce")
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            if col in CLEAN_INT_COLS:
                low, high = float(np.ceil(low)), float(np.floor(high))
            if pd.notna(s.min()):
                low = max(low, float(s.min()))
            if pd.notna(s.max()):
                high = min(high, float(s.max()))
            n_out = int(((s < low) | (s > high)).sum())
            df[col] = s.clip(low, high)
            if n_out:
                out_rows.append({"Признак": col, "Граница снизу": round(low, 2),
                                 "Граница сверху": round(high, 2),
                                 "Ограничено значений": n_out,
                                 "Доля, %": round(n_out / len(df) * 100, 1)})
        report["outliers"] = (pd.DataFrame(out_rows) if out_rows else
                              pd.DataFrame({"Инфо": ["Выбросов по правилу IQR не найдено"]}))
        report["outliers_total"] = int(sum(r["Ограничено значений"] for r in out_rows))

        # 5. Вычисляемые столбцы перенесены в слой enriched (см. enrich_data)
        report["rows_final"] = len(df)
        report["cols_final"] = df.shape[1]
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        report["errors"]["Очистка"] = msg
        print("ОШИБКА ОЧИСТКИ:", msg)
        traceback.print_exc()

    return df, report


def build_clean_txt(clean_rep, source):
    lines = ["ОТЧЁТ ОЧИСТКИ ДАННЫХ (слой cleaned) — проект «Отток клиентов»",
             f"Источник: {source}", f"Дата: {date.today().isoformat()}", "=" * 60]
    lines += ["", "ИТОГИ", "-" * 5,
              f"Строк до очистки: {clean_rep.get('rows_before', '—')}",
              f"Дубликатов по CustomerID удалено: {clean_rep.get('duplicates_removed', 0)}",
              f"Дубликатов по совпадению всех признаков удалено: "
              f"{clean_rep.get('duplicates_features_removed', 0)}",
              f"Строк после очистки: {clean_rep.get('rows_final', '—')}",
              f"Столбцов после очистки: {clean_rep.get('cols_final', '—')}",
              f"Пропусков до: {clean_rep.get('missing_before_total', '—')}"
              f" / после: {clean_rep.get('missing_after_total', '—')}",
              f"Значений ограничено винзорированием: {clean_rep.get('outliers_total', 0)}"]
    for title, key in [("ПРОПУСКИ: ЧЕМ ЗАПОЛНЕНЫ", "missing"),
                       ("СИНОНИМЫ КАТЕГОРИЙ", "synonyms"),
                       ("ВЫБРОСЫ (ВИНЗОРИРОВАНИЕ IQR)", "outliers")]:
        obj = clean_rep.get(key)
        lines += ["", title, "-" * len(title)]
        if obj is None or (hasattr(obj, "empty") and obj.empty):
            lines.append("(нет данных)")
        else:
            lines.append(obj.to_string(index=False))
    return "\n".join(lines)


def save_cleaned_to_pg(dfc):
    # Запись слоя cleaned в схему cleaned (таблица пересоздаётся целиком — дублей не будет).
    code_int = {"CityTier", "SatisfactionScore", "NumberOfDeviceRegistered", "Complain",
                TARGET}
    num_cols = set(CLEAN_NUM_COLS)
    col_types = {}
    for c in dfc.columns:
        if c == "id":
            continue
        if c in CLEAN_INT_COLS or c in code_int:
            col_types[c] = "INTEGER"
        elif c in num_cols:
            col_types[c] = "NUMERIC"
        else:
            col_types[c] = "TEXT"
    cols_sql = ",\n    ".join(f'"{c}" {t}' for c, t in col_types.items())
    create_sql = f'CREATE TABLE cleaned."ecom_customers" (\n    id SERIAL PRIMARY KEY,\n    {cols_sql}\n)'
    insert_cols = ", ".join(f'"{c}"' for c in col_types)
    placeholders = ", ".join(["%s"] * len(col_types))
    insert_sql = f'INSERT INTO cleaned."ecom_customers" ({insert_cols}) VALUES ({placeholders})'
    with psycopg.connect(host=DB_HOST, port=DB_PORT, dbname=DB_NAME, user=DB_USER,
                         password=DB_PASSWORD, connect_timeout=CONNECT_TIMEOUT) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE SCHEMA IF NOT EXISTS cleaned")
            cur.execute('DROP TABLE IF EXISTS cleaned."ecom_customers"')
            cur.execute(create_sql)
        with conn.cursor() as cur:
            for row in dfc.itertuples(index=False):
                vals = []
                for c, v in zip(dfc.columns, row):
                    if c == "id":
                        continue
                    if pd.isna(v):
                        vals.append(None)
                    elif c in num_cols or c in code_int:
                        vals.append(float(v))
                    else:
                        vals.append(str(v))
                cur.execute(insert_sql, vals)
        conn.commit()
    return len(dfc)


@st.cache_data(ttl=600, show_spinner=False)
def enrich_data(cleaned_df):
    # Слой enriched: обогащение — вычисляемые признаки. Ошибки не глотаются.
    report = {"errors": {}}
    try:
        f = cleaned_df.copy()
        if "CashbackAmount" in f.columns and "OrderCount" in f.columns:
            oc = pd.to_numeric(f["OrderCount"], errors="coerce").replace(0, np.nan)
            f["CashbackPerOrder"] = (pd.to_numeric(f["CashbackAmount"], errors="coerce")
                                     / oc).round(2).fillna(0.0)
        if "Tenure" in f.columns:
            t = pd.to_numeric(f["Tenure"], errors="coerce")
            f["TenureGroup"] = pd.cut(t, bins=[-np.inf, 12, 24, np.inf],
                                      labels=["Новый", "Средний", "Давний"]).astype(str)
        if "DaySinceLastOrder" in f.columns:
            d = pd.to_numeric(f["DaySinceLastOrder"], errors="coerce")
            f["IsDormant"] = (d > 7).astype(int)
        if "TenureGroup" in f.columns:
            vc = f["TenureGroup"].value_counts().reindex(["Новый", "Средний", "Давний"]).fillna(0)
            report["tenure_groups"] = pd.DataFrame({
                "Группа": vc.index, "Клиентов": vc.values.astype(int),
                "Доля, %": (vc.values / len(f) * 100).round(1) if len(f) else vc.values})
        report["dormant"] = int(f["IsDormant"].sum()) if "IsDormant" in f.columns else 0
        report["dormant_pct"] = round(report["dormant"] / len(f) * 100, 1) if len(f) else 0.0
        report["rows_final"] = len(f)
        report["cols_final"] = f.shape[1]
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        report["errors"]["Обогащение"] = msg
        print("ОШИБКА ОБОГАЩЕНИЯ:", msg)
        traceback.print_exc()
    return f, report


def build_enrich_txt(enrich_rep, source):
    lines = ["ОТЧЁТ ОБОГАЩЕНИЯ ДАННЫХ (слой enriched) — проект «Отток клиентов»",
             f"Источник: {source}", f"Дата: {date.today().isoformat()}", "=" * 60]
    lines += ["", "ИТОГИ", "-" * 5,
              f"Строк: {enrich_rep.get('rows_final', '—')}",
              f"Столбцов: {enrich_rep.get('cols_final', '—')}",
              f"Спящих клиентов (IsDormant = 1): {enrich_rep.get('dormant', '—')} "
              f"({enrich_rep.get('dormant_pct', '—')}%)",
              "Данные не удаляются и не изменяются — только добавляются признаки.",
              "Кодирование для ML (one-hot, порядковое) выполняется в слое features."]
    if enrich_rep.get("tenure_groups") is not None:
        lines += ["", "РАСПРЕДЕЛЕНИЕ ПО ГРУППАМ СТАЖА (TenureGroup)", "-" * 20]
        lines.append(enrich_rep["tenure_groups"].to_string(index=False))
    return "\n".join(lines)


def save_enriched_to_pg(dfe):
    # Запись слоя enriched в схему enriched (таблица пересоздаётся целиком).
    code_int = {"CityTier", "SatisfactionScore", "NumberOfDeviceRegistered", "Complain",
                "IsDormant", TARGET}
    num_cols = set(CLEAN_NUM_COLS) | {"CashbackPerOrder"}
    col_types = {}
    for c in dfe.columns:
        if c == "id":
            continue
        if c in CLEAN_INT_COLS or c in code_int:
            col_types[c] = "INTEGER"
        elif c in num_cols:
            col_types[c] = "NUMERIC"
        else:
            col_types[c] = "TEXT"
    cols_sql = ",\n    ".join(f'"{c}" {t}' for c, t in col_types.items())
    create_sql = f'CREATE TABLE enriched."ecom_customers" (\n    id SERIAL PRIMARY KEY,\n    {cols_sql}\n)'
    insert_cols = ", ".join(f'"{c}"' for c in col_types)
    placeholders = ", ".join(["%s"] * len(col_types))
    insert_sql = f'INSERT INTO enriched."ecom_customers" ({insert_cols}) VALUES ({placeholders})'
    with psycopg.connect(host=DB_HOST, port=DB_PORT, dbname=DB_NAME, user=DB_USER,
                         password=DB_PASSWORD, connect_timeout=CONNECT_TIMEOUT) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE SCHEMA IF NOT EXISTS enriched")
            cur.execute('DROP TABLE IF EXISTS enriched."ecom_customers"')
            cur.execute(create_sql)
        with conn.cursor() as cur:
            for row in dfe.itertuples(index=False):
                vals = []
                for c, v in zip(dfe.columns, row):
                    if c == "id":
                        continue
                    if pd.isna(v):
                        vals.append(None)
                    elif c in num_cols or c in code_int:
                        vals.append(float(v))
                    else:
                        vals.append(str(v))
                cur.execute(insert_sql, vals)
        conn.commit()
    return len(dfe)

# === END CLEAN PURE ===


# === FEATURES PURE ===
# Числовые признаки, подлежащие стандартизации (z-score: среднее 0, std 1).
FEATURE_NUM_COLS = ["Tenure", "WarehouseToHome", "HourSpendOnApp", "NumberOfAddress",
                    "OrderAmountHikeFromlastYear", "CouponUsed", "OrderCount",
                    "DaySinceLastOrder", "CashbackAmount", "CashbackPerOrder"]
# Номинальные категориальные признаки для one-hot кодирования.
FEATURE_ONEHOT_COLS = ["PreferredLoginDevice", "PreferredPaymentMode", "Gender",
                       "PreferedOrderCat", "MaritalStatus"]
# Числовые коды с понятным смыслом — остаются без изменений.
FEATURE_PASSTHROUGH = ["CityTier", "NumberOfDeviceRegistered", "SatisfactionScore",
                       "Complain", "IsDormant"]
# Порядковое кодирование TenureGroup: иерархия стажа сохраняется.
TENUREGROUP_ORDER = {"Новый": 0, "Средний": 1, "Давний": 2}
ORDINAL_COL = "TenureGroup_ord"


@st.cache_data(ttl=600, show_spinner=False)
def compute_features(cleaned_df):
    # Формирование матрицы признаков НА ЛЕТУ из слоя cleaned. Ошибки не глотаются.
    report = {"errors": {}}
    try:
        f = cleaned_df.copy()

        # 0. Убираем идентификаторы — они не предсказывают отток.
        drop_ids = [c for c in f.columns if c.lower() in ID_COLS]
        if drop_ids:
            f = f.drop(columns=drop_ids)

        # 1. Порядковое кодирование TenureGroup -> TenureGroup_ord (0/1/2).
        ordinal_map = []
        if "TenureGroup" in f.columns:
            f[ORDINAL_COL] = f["TenureGroup"].astype(str).map(TENUREGROUP_ORDER)
            if f[ORDINAL_COL].isna().any():
                f[ORDINAL_COL] = f[ORDINAL_COL].fillna(0).astype(int)
            f[ORDINAL_COL] = f[ORDINAL_COL].astype(int)
            f = f.drop(columns=["TenureGroup"])
            for k, v in TENUREGROUP_ORDER.items():
                ordinal_map.append({"Значение": k, "Код": v})

        # 2. One-hot кодирование номинальных категориальных признаков.
        oh_rows = []
        cols_present = [c for c in FEATURE_ONEHOT_COLS if c in f.columns]
        before = set(f.columns)
        if cols_present:
            f = pd.get_dummies(f, columns=cols_present, prefix_sep="_", dtype=int)
        new_oh = [c for c in f.columns if c not in before]
        for c in cols_present:
            created = [n for n in new_oh if n.startswith(c + "_")]
            oh_rows.append({"Исходный столбец": c, "Новых столбцов": len(created),
                            "Примеры": ", ".join(created[:4]) + ("…" if len(created) > 4 else "")})
        report["onehot"] = pd.DataFrame(oh_rows) if oh_rows else pd.DataFrame(
            {"Инфо": ["Номинальные столбцы не найдены"]})
        report["onehot_new"] = new_oh

        # 2.5. Дедупликация после кодирования: синонимы слились, выбросы «прижались» —
        #      часть строк стала идентичной (устранение утечки, шаг после очистки).
        dedup_cols = [c for c in f.columns if c != TARGET]
        before_dedup = len(f)
        f = f.drop_duplicates(subset=dedup_cols, keep="first").reset_index(drop=True)
        report["duplicates_encoded_removed"] = before_dedup - len(f)

        # 3. Стандартизация числовых признаков (z-score, как StandardScaler).
        scale_rows = []
        for col in FEATURE_NUM_COLS:
            if col not in f.columns:
                continue
            s = pd.to_numeric(f[col], errors="coerce")
            mu = float(s.mean())
            sd = float(s.std(ddof=0))
            if not np.isfinite(sd) or sd == 0:
                sd = 1.0
            f[col] = (s - mu) / sd
            scale_rows.append({"Признак": col,
                               "Среднее до": round(mu, 3), "Std до": round(sd, 3),
                               "Среднее после": round(float(f[col].mean()), 4),
                               "Std после": round(float(f[col].std(ddof=0)), 4)})
        report["scaling"] = pd.DataFrame(scale_rows)

        # 4. Целевая переменная — в конец, без масштабирования.
        if TARGET in f.columns:
            f[TARGET] = pd.to_numeric(f[TARGET], errors="coerce")
            f = f.dropna(subset=[TARGET])
            f[TARGET] = f[TARGET].astype(int)
            f = f[[c for c in f.columns if c != TARGET] + [TARGET]]

        report["rows_final"] = len(f)
        report["cols_final"] = f.shape[1]
        report["n_onehot"] = len(new_oh)
        report["n_scaled"] = len(scale_rows)
        report["n_passthrough"] = sum(1 for c in FEATURE_PASSTHROUGH if c in f.columns)

        # 5. Корреляции всех признаков матрицы с Churn.
        if TARGET in f.columns:
            corr = f.corr(numeric_only=True)[TARGET].drop(TARGET).dropna()
            corr = corr.reindex(corr.abs().sort_values(ascending=False).index).round(3)
            report["corr"] = corr.rename("Корреляция с Churn").to_frame()
        else:
            report["corr"] = None
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        report["errors"]["Формирование признаков"] = msg
        print("ОШИБКА FEATURES:", msg)
        traceback.print_exc()

    return f, report


def build_features_txt(feat_rep, source):
    lines = ["ОТЧЁТ ФОРМИРОВАНИЯ ПРИЗНАКОВ (слой features) — проект «Отток клиентов»",
             f"Источник: {source}", f"Дата: {date.today().isoformat()}", "=" * 60]
    lines += ["", "ИТОГИ", "-" * 5,
              f"Строк: {feat_rep.get('rows_final', '—')}",
              f"Удалено дубликатов после кодирования: {feat_rep.get('duplicates_encoded_removed', 0)}",
              f"Столбцов матрицы: {feat_rep.get('cols_final', '—')}"
              f" (one-hot: {feat_rep.get('n_onehot', 0)}, масштабировано: {feat_rep.get('n_scaled', 0)},"
              f" без изменений: {feat_rep.get('n_passthrough', 0)} + TenureGroup_ord)",
              "Целевая переменная Churn — последний столбец, без масштабирования."]
    lines += ["", "ПОРЯДКОВОЕ КОДИРОВАНИЕ (TenureGroup -> TenureGroup_ord)", "-" * 20]
    for r in [{"Значение": k, "Код": v} for k, v in TENUREGROUP_ORDER.items()]:
        lines.append(f"{r['Значение']} -> {r['Код']}")
    lines += ["", "ONE-HOT КОДИРОВАНИЕ", "-" * 20]
    lines.append(feat_rep.get("onehot").to_string(index=False) if feat_rep.get("onehot") is not None else "(нет данных)")
    lines += ["", "СТАНДАРТИЗАЦИЯ ЧИСЛОВЫХ ПРИЗНАКОВ (z-score)", "-" * 20]
    lines.append(feat_rep.get("scaling").to_string(index=False) if feat_rep.get("scaling") is not None else "(нет данных)")
    lines += ["", "КОРРЕЛЯЦИИ ПРИЗНАКОВ С CHURN (по модулю, по убыванию)", "-" * 20]
    lines.append(feat_rep.get("corr").to_string() if feat_rep.get("corr") is not None else "(нет данных)")
    return "\n".join(lines)


def save_features_to_pg(dff):
    # Запись слоя features в схему features (таблица пересоздаётся целиком).
    col_types = {}
    for c in dff.columns:
        if c == TARGET:
            col_types[c] = "INTEGER"
        elif c in FEATURE_NUM_COLS:
            col_types[c] = "DOUBLE PRECISION"
        else:
            col_types[c] = "INTEGER"
    cols_sql = ",\n    ".join(f'"{c}" {t}' for c, t in col_types.items())
    create_sql = f'CREATE TABLE features."ecom_customers" (\n    id SERIAL PRIMARY KEY,\n    {cols_sql}\n)'
    insert_cols = ", ".join(f'"{c}"' for c in col_types)
    placeholders = ", ".join(["%s"] * len(col_types))
    insert_sql = f'INSERT INTO features."ecom_customers" ({insert_cols}) VALUES ({placeholders})'
    with psycopg.connect(host=DB_HOST, port=DB_PORT, dbname=DB_NAME, user=DB_USER,
                         password=DB_PASSWORD, connect_timeout=CONNECT_TIMEOUT) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE SCHEMA IF NOT EXISTS features")
            cur.execute('DROP TABLE IF EXISTS features."ecom_customers"')
            cur.execute(create_sql)
        with conn.cursor() as cur:
            for row in dff.itertuples(index=False):
                vals = []
                for c, v in zip(dff.columns, row):
                    if pd.isna(v):
                        vals.append(None)
                    elif col_types[c] == "INTEGER":
                        vals.append(int(v))
                    else:
                        vals.append(float(v))
                cur.execute(insert_sql, vals)
        conn.commit()
    return len(dff)
# === END FEATURES PURE ===


@st.cache_resource(show_spinner=False)
def load_model_cached():
    # Модель и model_meta.json читаются с диска один раз за жизнь контейнера.
    import json
    import joblib
    _here = os.path.dirname(os.path.abspath(__file__))
    _model_candidates = [
        os.path.join(_here, "churn_model.joblib"),
        os.path.join(os.getcwd(), "churn_model.joblib"),
        os.path.join(os.path.dirname(os.getcwd()), "churn_model.joblib"),
        os.path.join(_here, "models", "churn_model.joblib"),
    ]
    _model_path = next((p for p in _model_candidates if os.path.exists(p)), None)
    if _model_path is None:
        return None, None
    with open(os.path.join(os.path.dirname(_model_path), "model_meta.json"),
              encoding="utf-8") as _f:
        meta = json.load(_f)
    return joblib.load(_model_path), meta


@st.cache_data(ttl=600, show_spinner=False)
def load_features_from_pg():
    # Таблица features из PostgreSQL — раз в 10 минут, а не на каждое обновление.
    if not PSYCOPG_OK:
        return None, None
    try:
        with psycopg.connect(host=DB_HOST, port=DB_PORT, dbname=DB_NAME, user=DB_USER,
                             password=DB_PASSWORD, connect_timeout=CONNECT_TIMEOUT) as _conn:
            return pd.read_sql('SELECT * FROM features."ecom_customers"', _conn), None
    except Exception as _e:
        return None, f"{type(_e).__name__}: {_e}"

st.set_page_config(page_title="Хранилище данных: отток клиентов", layout="wide")
st.title("Хранилище данных проекта: отток клиентов")

df, source, pg_error = load_data_cached()

if df is None:
    st.warning("Нет соединения с PostgreSQL и не найден CSV в папке data.")
    if pg_error:
        st.text(f"Причина: {pg_error}")
    st.stop()

st.caption(f"Источник: {source} | PostgreSQL — {DB_NAME}, порт {DB_PORT}")

tab_raw, tab_cleaned, tab_enriched, tab_features, tab_eda, tab_predict, tab_about = st.tabs(
    ["Raw", "Cleaned", "Enriched", "Features", "EDA", "Прогноз", "О проекте"])

with tab_raw:
    st.header("Слой raw — данные «как есть» из Excel")
    st.caption(f"Строк: {len(df)}, столбцов: {df.shape[1]}. Типы на этом слое НЕ меняем: "
               "все столбцы TEXT, пустые ячейки хранятся пустыми строками.")
    st.dataframe(df.head(20), use_container_width=True)

with tab_cleaned:
    st.header("Слой cleaned — очищенные данные")
    st.caption("Очистка выполняется на лету из слоя raw — сам raw не изменяется. "
               "Правила: дубликаты по CustomerID; дубликаты по совпадению всех признаков "
               "(устранение утечки Train/Test); пропуски — медиана (числовые) и мода "
               "(категориальные); выбросы — винзорирование по границам IQR; синонимы "
               "категорий слиты.")

    cleaned, clean_rep = clean_data(df)

    for name, err in clean_rep["errors"].items():
        st.error(f"Очистка «{name}»: {err}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Строк: до → после",
              f"{clean_rep.get('rows_before', '—')} → {clean_rep.get('rows_final', '—')}")
    c2.metric("Дубликатов удалено",
              f"{clean_rep.get('duplicates_removed', 0)} + "
              f"{clean_rep.get('duplicates_features_removed', 0)}")
    c3.metric("Пропусков: до → после",
              f"{clean_rep.get('missing_before_total', '—')} → "
              f"{clean_rep.get('missing_after_total', '—')}")
    c4.metric("Ограничено выбросов", f"{clean_rep.get('outliers_total', 0)}")

    st.subheader("Пропуски: чем заполнены")
    st.dataframe(clean_rep.get("missing"), use_container_width=True)

    st.subheader("Синонимы категорий")
    st.dataframe(clean_rep.get("synonyms"), use_container_width=True)

    st.subheader("Выбросы: винзорирование по IQR")
    st.dataframe(clean_rep.get("outliers"), use_container_width=True)

    st.subheader("Очищенные данные")
    st.caption(f"Строк: {len(cleaned)}, столбцов: {cleaned.shape[1]}.")
    st.dataframe(cleaned.head(20), use_container_width=True)

    st.subheader("Выгрузка и сохранение слоя")
    st.download_button("Скачать отчёт очистки (TXT)", build_clean_txt(clean_rep, source),
                       file_name="cleaning_report.txt", mime="text/plain")
    try:
        import openpyxl  # noqa: F401
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as xl:
            cleaned.head(200).to_excel(xl, sheet_name="Данные (первые 200)", index=False)
            clean_rep.get("missing").to_excel(xl, sheet_name="Пропуски", index=False)
            clean_rep.get("synonyms").to_excel(xl, sheet_name="Синонимы", index=False)
            clean_rep.get("outliers").to_excel(xl, sheet_name="Выбросы", index=False)
        st.download_button("Скачать таблицы (XLSX)", buf.getvalue(),
                           file_name="cleaned_tables.xlsx",
                           mime="application/vnd.openxmlformats-officedocument."
                                "spreadsheetml.sheet")
    except ImportError:
        st.info("Для XLSX нужен пакет openpyxl: pip install openpyxl")

    if PSYCOPG_OK:
        if st.button("Сохранить слой cleaned в PostgreSQL"):
            try:
                n_rows = save_cleaned_to_pg(cleaned)
                st.success(f'Готово: схема cleaned, таблица "ecom_customers" — {n_rows} '
                           f'строк. Таблица пересоздаётся целиком, дублей не будет. '
                           f'Raw не изменён.')
            except Exception as e:
                st.error(f"Ошибка сохранения в PostgreSQL: {type(e).__name__}: {e}")
                traceback.print_exc()
    else:
        st.info("psycopg не установлен — сохранение в базу недоступно "
                "(pip install psycopg).")

with tab_enriched:
    st.header("Слой enriched — обогащённые данные")
    st.caption("Обогащение выполняется на лету из слоя cleaned — сам cleaned не "
               "изменяется. Добавляются вычисляемые признаки: CashbackPerOrder "
               "(кэшбэк на один заказ), TenureGroup (группа по стажу: Новый ≤ 12 мес., "
               "Средний 13–24, Давний > 24), IsDormant (флаг «не заказывал дольше "
               "7 дней»).")

    enriched, enrich_rep = enrich_data(cleaned)

    for name, err in enrich_rep["errors"].items():
        st.error(f"Обогащение «{name}»: {err}")

    c1, c2, c3 = st.columns(3)
    c1.metric("Строк", f"{enrich_rep.get('rows_final', '—')}")
    c2.metric("Столбцов", f"{enrich_rep.get('cols_final', '—')}")
    c3.metric("Спящих клиентов", f"{enrich_rep.get('dormant', '—')} "
                                 f"({enrich_rep.get('dormant_pct', '—')}%)")

    st.subheader("Распределение по группам стажа (TenureGroup)")
    if enrich_rep.get("tenure_groups") is not None:
        st.dataframe(enrich_rep["tenure_groups"], use_container_width=True)

    st.subheader("Обогащённые данные")
    st.dataframe(enriched.head(20), use_container_width=True)

    st.subheader("Выгрузка и сохранение слоя")
    st.download_button("Скачать отчёт обогащения (TXT)",
                       build_enrich_txt(enrich_rep, source),
                       file_name="enriched_report.txt", mime="text/plain")
    try:
        import openpyxl  # noqa: F401
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as xl:
            enriched.head(200).to_excel(xl, sheet_name="Данные (первые 200)", index=False)
            if enrich_rep.get("tenure_groups") is not None:
                enrich_rep["tenure_groups"].to_excel(xl, sheet_name="TenureGroup", index=False)
        st.download_button("Скачать таблицы (XLSX)", buf.getvalue(),
                           file_name="enriched_tables.xlsx",
                           mime="application/vnd.openxmlformats-officedocument."
                                "spreadsheetml.sheet")
    except ImportError:
        st.info("Для XLSX нужен пакет openpyxl: pip install openpyxl")

    if PSYCOPG_OK:
        if st.button("Сохранить слой enriched в PostgreSQL"):
            try:
                n_rows = save_enriched_to_pg(enriched)
                st.success(f'Готово: схема enriched, таблица "ecom_customers" — '
                           f'{n_rows} строк. Таблица пересоздаётся целиком. '
                           f'Cleaned не изменён.')
            except Exception as e:
                st.error(f"Ошибка сохранения в PostgreSQL: {type(e).__name__}: {e}")
                traceback.print_exc()
    else:
        st.info("psycopg не установлен — сохранение в базу недоступно "
                "(pip install psycopg).")

with tab_features:
    st.header("Слой features — признаки для модели")
    st.caption("Матрица признаков формируется на лету из слоя enriched — сам enriched не "
               "изменяется. Правила: порядковое кодирование TenureGroup (0/1/2); one-hot "
               "для номинальных категориальных; стандартизация числовых (z-score: "
               "среднее 0, std 1); идентификаторы удалены; Churn — последний столбец, "
               "без масштабирования.")

    features, feat_rep = compute_features(enriched)

    for name, err in feat_rep["errors"].items():
        st.error(f"Features «{name}»: {err}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Строк", f"{feat_rep.get('rows_final', '—')}")
    c2.metric("Столбцов матрицы", f"{feat_rep.get('cols_final', '—')}")
    c3.metric("One-hot столбцов", f"{feat_rep.get('n_onehot', 0)}")
    c4.metric("Масштабировано", f"{feat_rep.get('n_scaled', 0)}")

    st.subheader("Порядковое кодирование (TenureGroup)")
    st.markdown("TenureGroup_ord: **Новый = 0, Средний = 1, Давний = 2** — иерархия "
                "стажа сохраняется, порядок категорий не теряется.")

    st.subheader("One-hot кодирование номинальных признаков")
    st.dataframe(feat_rep.get("onehot"), use_container_width=True)

    st.subheader("Стандартизация числовых признаков (z-score)")
    st.dataframe(feat_rep.get("scaling"), use_container_width=True)
    st.caption("Параметры (среднее и std) фиксируются в этом отчёте — по ним можно "
               "воспроизвести преобразование на новых данных.")

    st.subheader("Корреляции признаков матрицы с Churn")
    if feat_rep.get("corr") is not None:
        st.dataframe(feat_rep["corr"], use_container_width=True)
        st.bar_chart(feat_rep["corr"]["Корреляция с Churn"])
    else:
        st.info("Корреляции не рассчитаны: нет столбца Churn.")

    st.subheader("Матрица признаков")
    st.caption(f"Строк: {len(features)}, столбцов: {features.shape[1]}. "
               f"Churn — последний столбец.")
    st.dataframe(features.head(20), use_container_width=True)

    st.subheader("Выгрузка и сохранение слоя")
    st.download_button("Скачать отчёт features (TXT)", build_features_txt(feat_rep, source),
                       file_name="features_report.txt", mime="text/plain")
    try:
        import openpyxl  # noqa: F401
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as xl:
            features.head(200).to_excel(xl, sheet_name="Матрица (первые 200)", index=False)
            feat_rep.get("onehot").to_excel(xl, sheet_name="One-hot", index=False)
            feat_rep.get("scaling").to_excel(xl, sheet_name="Масштабирование", index=False)
            if feat_rep.get("corr") is not None:
                feat_rep["corr"].to_excel(xl, sheet_name="Корреляции")
        st.download_button("Скачать таблицы (XLSX)", buf.getvalue(),
                           file_name="features_tables.xlsx",
                           mime="application/vnd.openxmlformats-officedocument."
                                "spreadsheetml.sheet")
    except ImportError:
        st.info("Для XLSX нужен пакет openpyxl: pip install openpyxl")

    if PSYCOPG_OK:
        if st.button("Сохранить слой features в PostgreSQL"):
            try:
                n_rows = save_features_to_pg(features)
                st.success(f'Готово: схема features, таблица "ecom_customers" — {n_rows} '
                           f'строк, {features.shape[1]} столбцов. Таблица пересоздаётся '
                           f'целиком. Слои raw и cleaned не изменены.')
            except Exception as e:
                st.error(f"Ошибка сохранения в PostgreSQL: {type(e).__name__}: {e}")
                traceback.print_exc()
    else:
        st.info("psycopg не установлен — сохранение в базу недоступно "
                "(pip install psycopg).")

with tab_eda:
    st.header("EDA — разведочный анализ")
    st.caption("Расчёт по сырым данным, до очистки. Типы приведены на лету, слой raw не изменён.")
    res = compute_eda(df)

    for name, err in res["errors"].items():
        st.error(f"Блок «{name}»: {err}")

    st.subheader("1. Структура датасета")
    if res.get("structure") is not None:
        st.dataframe(res["structure"], use_container_width=True)

    st.subheader("2. Статистика числовых признаков")
    if res.get("num_stats") is not None:
        st.dataframe(res["num_stats"], use_container_width=True)

    st.subheader("3. Статистика категориальных признаков")
    if res.get("cat_stats") is not None:
        st.dataframe(res["cat_stats"], use_container_width=True)
    if res["cat_cols"]:
        st.markdown("**Подробное распределение по признаку**")
        col_choice = st.selectbox("Признак", res["cat_cols"])
        vc = df[col_choice].value_counts(dropna=False)
        dist = pd.DataFrame({"Строк": vc, "Доля, %": (vc / len(df) * 100).round(1)})
        st.dataframe(dist, use_container_width=True)
        if TARGET in df.columns:
            tmp = pd.DataFrame({"grp": df[col_choice],
                                "ch": pd.to_numeric(df[TARGET], errors="coerce")}).dropna()
            if len(tmp):
                rates = tmp.groupby("grp")["ch"].mean().sort_values() * 100
                if len(rates):
                    st.bar_chart(rates.round(1))

    st.subheader("4. Корреляции с целевой переменной")
    if res.get("corr") is not None:
        st.dataframe(res["corr"], use_container_width=True)
        st.bar_chart(res["corr"]["Корреляция с Churn"])
    else:
        st.info("Корреляции не рассчитаны: нет числовых признаков или столбца Churn.")

    st.subheader("5. Выбросы (метод IQR)")
    if res.get("outliers") is not None:
        st.dataframe(res["outliers"], use_container_width=True)

    st.subheader("6. Сбалансированность целевой переменной")
    b = res.get("balance")
    if b:
        c1, c2, c3 = st.columns(3)
        c1.metric("Остались (0)", f"{b['Остались (0)']}", f"{b['Доля оставшихся, %']}%")
        c2.metric("Ушли (1)", f"{b['Ушли (1)']}", f"{b['Доля ушедших, %']}%")
        c3.metric("Соотношение классов", b["Соотношение классов"])
        st.markdown("**Вывод:** классы несбалансированы — ушедших заметно меньше. "
                    "При обучении модели нужны метрики, устойчивые к дисбалансу "
                    "(F1, ROC-AUC), а не только accuracy.")
    else:
        st.info("Столбец Churn не найден.")

    st.subheader("Выгрузка результатов для презентации")
    st.download_button("Скачать отчёт (TXT)", build_txt_report(res, source),
                       file_name="eda_report.txt", mime="text/plain")
    try:
        import openpyxl  # noqa: F401
        buf = io.BytesIO()
        index_sheets = {"2 Числовые", "4 Корреляции"}
        with pd.ExcelWriter(buf, engine="openpyxl") as xl:
            for name, frame in build_sheets(res, df).items():
                frame.to_excel(xl, sheet_name=name[:31], index=name in index_sheets)
        st.download_button("Скачать таблицы (XLSX)", buf.getvalue(),
                           file_name="eda_tables.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    except ImportError:
        st.info("Для XLSX нужен пакет openpyxl: pip install openpyxl")

with tab_predict:
    st.header("Прогноз оттока — финальная модель")
    st.caption("Модель: HistGradientBoostingClassifier (evaluate_final.py). Порог 0,25 подобран "
               "кросс-валидацией на Train; метрики на Test: Precision 0,910, Recall 0,915, "
               "F1 0,912, ROC-AUC 0,991.")

    try:
        import json
        import platform
        import sklearn
        import joblib
        _LIBS_OK = True
    except ImportError as _e:
        _LIBS_OK = False
        st.warning(f"Нужен пакет joblib (pip install joblib): {_e}")

    # --- Модель и метаданные — из кэша (грузятся с диска один раз) ---
    model, meta = load_model_cached()

    if not _LIBS_OK:
        pass
    elif model is None:
        st.warning("Файлы модели не найдены (churn_model.joblib, model_meta.json). "
                   "Запустите в терминале: python evaluate_final.py")
    else:
        try:
            thr = float(meta["threshold"])

            # --- Проверка окружения (как в load_model.py) ---
            st.subheader("Проверка окружения")
            checks = []
            checks.append(("Python", meta.get("python_version", "?"),
                           platform.python_version(),
                           platform.python_version() == meta.get("python_version")))
            checks.append(("scikit-learn", meta.get("sklearn_version", "?"),
                           sklearn.__version__, sklearn.__version__ == meta.get("sklearn_version")))
            for _name, _exp, _got, _ok in checks:
                st.markdown(f"{'✅' if _ok else '⚠️'} **{_name}**: ожидалось {_exp}, "
                            f"получено {_got}" + ("" if _ok else " — обновите requirements.txt"))

            # --- Данные строго из слоя features (как при обучении модели) ---
            feat_pg, _pg_err = load_features_from_pg()

            if feat_pg is None:
                st.warning("Слой features недоступен в PostgreSQL. Запустите приложение с "
                           "доступом к базе или сохраните слой features по кнопке на вкладке Features.")
            else:
                missing = [c for c in meta["features"] if c not in feat_pg.columns]
                if missing:
                    st.error(f"В слое features нет столбцов модели: {missing}. Пересохраните слой.")
                else:
                    X_all = feat_pg[meta["features"]]
                    st.caption(f"Данные: таблица features.\"ecom_customers\" — {len(X_all)} строк, "
                               f"{len(X_all.columns)} признаков (порядок и состав как при обучении).")
                    # --- Блок 4.1: онлайн-хранилище признаков (feature store) — v3 ---
                    st.subheader("Онлайн-хранилище признаков (feature store) — v3")
                    fs_feats, fs_source, fs_id_clean, fs_vals = None, None, "", {}
                    if not FS_OK:
                        st.warning(f"Feature store недоступен: {FS_IMPORT_ERROR}")
                    else:
                        try:
                            _r = fs_redis()
                            _n_keys = int(_r.scard(FS_INDEX_KEY) or 0)
                            if _n_keys == 0:
                                if st.button("Наполнить онлайн-хранилище из offline"):
                                    _n_keys = fs_warmup_all(_r)
                                    st.success(f"Онлайн-хранилище наполнено: {_n_keys} клиентов.")
                            st.caption(f"Клиентов в онлайн-хранилище (Redis): {_n_keys}. "
                                       "Чтение — read-through: при промахе кэша признаки берутся "
                                       "из PostgreSQL и кэш прогревается.")
                            fs_id = st.text_input("CustomerID для подтягивания признаков из "
                                                  "онлайн-хранилища (можно оставить пустым)", "")
                            if fs_id.strip():
                                fs_id_clean = fs_id.strip()
                                if not fs_id_clean.isdigit():
                                    st.error("CustomerID должен быть числом.")
                                    fs_id_clean = ""
                                else:
                                    fs_feats, fs_source = get_online_features(int(fs_id_clean), _r)
                                    if fs_feats is None:
                                        st.warning(f"Клиент {fs_id_clean} не найден в feature store — "
                                                   "прогноз по данным формы.")
                            if fs_feats is not None:
                                st.success(f"Признаки клиента {fs_id_clean} получены из "
                                           f"онлайн-хранилища (источник: **{fs_source}**) и "
                                           "подставлены в форму ниже.")
                                st.dataframe(pd.DataFrame(
                                    [{"Признак": k, "Значение": v} for k, v in fs_feats.items()]
                                ).set_index("Признак"), use_container_width=True)
                                try:
                                    fs_vals["Tenure"] = float(fs_feats["tenure_months"])
                                    fs_vals["DaySinceLastOrder"] = float(fs_feats["days_since_last_order"])
                                    fs_vals["SatisfactionScore"] = int(float(fs_feats["satisfaction_score"]))
                                    fs_vals["Complain"] = int(float(fs_feats["complain"]))
                                    _oc = float(fs_feats["order_count"])
                                    if _oc > 0:
                                        fs_vals["OrderCount"] = _oc
                                        fs_vals["CashbackAmount"] = round(
                                            float(fs_feats["cashback_per_order"]) * _oc, 2)
                                except (KeyError, ValueError):
                                    fs_vals = {}
                                # границы виджетов формы (винзорирование всё равно применится)
                                _b = {"Tenure": (0.0, 61.0), "DaySinceLastOrder": (0.0, 46.0),
                                      "OrderCount": (1.0, 16.0), "CashbackAmount": (0.0, 324.99)}
                                for _k, (_lo, _hi) in _b.items():
                                    if _k in fs_vals:
                                        fs_vals[_k] = min(max(float(fs_vals[_k]), _lo), _hi)
                                fs_vals["SatisfactionScore"] = int(min(max(fs_vals.get("SatisfactionScore", 3), 1), 5))
                                fs_vals["Complain"] = int(min(max(fs_vals.get("Complain", 0), 0), 1))
                        except Exception as e:
                            st.error(f"Ошибка feature store: {type(e).__name__}: {e}")
                    fs_tag = fs_id_clean if fs_feats is not None else "none"

                    # --- Прогноз по данным клиента — форма ввода ---
                    st.subheader("Прогноз по данным клиента — форма ввода")
                    st.caption("Значения автоматически прогоняются через тот же конвейер, что и при "
                               "обучении: синонимы категорий → винзорирование IQR → вычисляемые признаки "
                               "(CashbackPerOrder, TenureGroup, IsDormant) → кодирование → стандартизация.")

                    # --- Пресеты профилей для демонстрации (кнопки компактные, слева) ---
                    bc1, bc2, bc3 = st.columns([2, 2, 5])
                    _risky = bc1.button("Рискованный профиль → «Уйдёт»")
                    _good = bc2.button("Благополучный профиль → «Останется»")
                    if _risky:
                        st.session_state[f"fs_{fs_tag}_Tenure"] = 2.0
                        st.session_state[f"fs_{fs_tag}_DaySinceLastOrder"] = 30.0
                        st.session_state[f"fs_{fs_tag}_OrderCount"] = 1.0
                        st.session_state["pf_coupons"] = 0
                        st.session_state["pf_hour"] = 1.0
                        st.session_state[f"fs_{fs_tag}_CashbackAmount"] = 0.0
                        st.session_state["pf_hike"] = 25.0
                        st.session_state["pf_address"] = 1.0
                        st.session_state["pf_devices"] = 1
                        st.session_state[f"fs_{fs_tag}_SatisfactionScore"] = 1
                        st.session_state["pf_city"] = 3
                        st.session_state["pf_login"] = "Mobile Phone"
                        st.session_state["pf_payment"] = "E wallet"
                        st.session_state["pf_ordercat"] = "Mobile Phone"
                        st.session_state["pf_gender"] = "Male"
                        st.session_state["pf_marital"] = "Single"
                        st.session_state[f"fs_{fs_tag}_Complain"] = "Да"
                    if _good:
                        st.session_state[f"fs_{fs_tag}_Tenure"] = 30.0
                        st.session_state[f"fs_{fs_tag}_DaySinceLastOrder"] = 1.0
                        st.session_state[f"fs_{fs_tag}_OrderCount"] = 6.0
                        st.session_state["pf_coupons"] = 3
                        st.session_state["pf_hour"] = 3.0
                        st.session_state[f"fs_{fs_tag}_CashbackAmount"] = 250.0
                        st.session_state["pf_hike"] = 15.0
                        st.session_state["pf_address"] = 3.0
                        st.session_state["pf_devices"] = 4
                        st.session_state[f"fs_{fs_tag}_SatisfactionScore"] = 5
                        st.session_state["pf_city"] = 1
                        st.session_state["pf_login"] = "Computer"
                        st.session_state["pf_payment"] = "Credit Card"
                        st.session_state["pf_ordercat"] = "Laptop & Accessory"
                        st.session_state["pf_gender"] = "Female"
                        st.session_state["pf_marital"] = "Married"
                        st.session_state[f"fs_{fs_tag}_Complain"] = "Нет"


                    WINSOR_BOUNDS = {
                        "Tenure": (0.0, 33.0), "WarehouseToHome": (5.0, 34.0),
                        "HourSpendOnApp": (1.0, 4.0), "NumberOfAddress": (1.0, 12.0),
                        "OrderAmountHikeFromlastYear": (11.0, 25.5), "CouponUsed": (0.0, 3.0),
                        "OrderCount": (1.0, 6.0), "DaySinceLastOrder": (0.0, 14.5),
                        "CashbackAmount": (67.86, 276.0)}
                    TRAIN_SCALE = {
                        "Tenure": (10.090, 8.323), "WarehouseToHome": (15.353, 8.054),
                        "HourSpendOnApp": (2.932, 0.705), "NumberOfAddress": (4.186, 2.543),
                        "OrderAmountHikeFromlastYear": (15.662, 3.569), "CouponUsed": (1.380, 0.966),
                        "OrderCount": (2.516, 1.697), "DaySinceLastOrder": (4.401, 3.414),
                        "CashbackAmount": (175.674, 44.583), "CashbackPerOrder": (96.342, 50.762)}
                    SYNONYMS_MAP = {
                        "PreferredLoginDevice": {"Phone": "Mobile Phone"},
                        "PreferedOrderCat": {"Mobile": "Mobile Phone"},
                        "PreferredPaymentMode": {"CC": "Credit Card", "COD": "Cash on Delivery"}}
                    TG_ORDER = {"Новый": 0, "Средний": 1, "Давний": 2}

                    def build_feature_row(inp):
                        # Ввод пользователя -> та же цепочка преобразований, что при обучении:
                        # синонимы -> винзорирование -> вычисляемые признаки -> one-hot -> z-score.
                        v, clips = dict(inp), []
                        for col, mapping in SYNONYMS_MAP.items():
                            if v.get(col) in mapping:
                                v[col] = mapping[v[col]]
                        for col, (lo, hi) in WINSOR_BOUNDS.items():
                            x = float(v[col])
                            if x < lo or x > hi:
                                clips.append((col, x, min(max(x, lo), hi)))
                                v[col] = min(max(x, lo), hi)
                        v["CashbackPerOrder"] = round(float(v["CashbackAmount"]) / float(v["OrderCount"]), 2)
                        v["TenureGroup"] = ("Новый" if v["Tenure"] <= 12
                                            else "Средний" if v["Tenure"] <= 24 else "Давний")
                        v["IsDormant"] = int(float(v["DaySinceLastOrder"]) > 7)
                        row = {"id": 2500}
                        for col in TRAIN_SCALE:
                            mu, sd = TRAIN_SCALE[col]
                            row[col] = (float(v[col]) - mu) / sd
                        for col in ["CityTier", "NumberOfDeviceRegistered", "SatisfactionScore",
                                    "Complain", "IsDormant"]:
                            row[col] = int(v[col])
                        tg_code = TG_ORDER[v["TenureGroup"]]
                        row["TenureGroup_ord"] = tg_code
                        for col in ["PreferredLoginDevice", "PreferredPaymentMode", "Gender",
                                    "PreferedOrderCat", "MaritalStatus"]:
                            row[f"{col}_{v[col]}"] = 1
                        return pd.Series(row, dtype=float).reindex(meta["features"], fill_value=0), clips, v, tg_code

                    with st.form("predict_form"):
                        c1, c2, c3 = st.columns(3)
                        with c1:
                            st.markdown("**Активность**")
                            tenure = st.number_input("Tenure — стаж, мес.", 0.0, 61.0,
                                                     value=fs_vals.get("Tenure", 9.0),
                                                     key=f"fs_{fs_tag}_Tenure")
                            days = st.slider("DaySinceLastOrder — дней с последнего заказа", 0.0, 46.0,
                                             value=fs_vals.get("DaySinceLastOrder", 3.0),
                                             step=1.0, key=f"fs_{fs_tag}_DaySinceLastOrder")
                            orders = st.slider("OrderCount — заказов за период", 1.0, 16.0,
                                            value=fs_vals.get("OrderCount", 2.0),
                                            step=1.0, key=f"fs_{fs_tag}_OrderCount")
                            coupons = st.slider("CouponUsed — использовано купонов", 0.0, 16.0, 1.0, 1.0, key="pf_coupons")
                            hour = st.slider("HourSpendOnApp — часов в приложении", 0.0, 5.0, 3.0, 0.5, key="pf_hour")
                        with c2:
                            st.markdown("**Заказы и деньги**")
                            cashback = st.number_input("CashbackAmount — средний кэшбэк", 0.0, 324.99,
                                                       value=fs_vals.get("CashbackAmount", 163.28),
                                                       key=f"fs_{fs_tag}_CashbackAmount")
                            hike = st.number_input("OrderAmountHikeFromlastYear — прирост заказов, %",
                                                   0.0, 26.0, 15.0, key="pf_hike")
                            address = st.number_input("NumberOfAddress — число адресов", 1.0, 22.0, 3.0, key="pf_address")
                            devices = st.select_slider("NumberOfDeviceRegistered — устройств",
                                                       options=[1, 2, 3, 4, 5, 6], value=4, key="pf_devices")
                            satisfaction = st.slider("SatisfactionScore — удовлетворённость", 1, 5,
                                                  value=int(fs_vals.get("SatisfactionScore", 3)),
                                                  key=f"fs_{fs_tag}_SatisfactionScore")
                        with c3:
                            st.markdown("**Профиль**")
                            city = st.select_slider("CityTier — уровень города", options=[1, 2, 3], value=1, key="pf_city")
                            login = st.selectbox("PreferredLoginDevice — устройство входа",
                                                 ["Mobile Phone", "Computer", "Phone"], key="pf_login")
                            payment = st.selectbox("PreferredPaymentMode — способ оплаты",
                                                   ["Credit Card", "Debit Card", "E wallet", "UPI",
                                                    "Cash on Delivery", "CC", "COD"], key="pf_payment")
                            ordercat = st.selectbox("PreferedOrderCat — категория заказов",
                                                    ["Laptop & Accessory", "Mobile Phone", "Fashion",
                                                     "Grocery", "Others", "Mobile"], key="pf_ordercat")
                            gender = st.selectbox("Gender", ["Male", "Female"], key="pf_gender")
                            marital = st.selectbox("MaritalStatus", ["Married", "Single", "Divorced"], key="pf_marital")
                            complain = st.radio("Complain — была жалоба", ["Нет", "Да"],
                                                 index=int(fs_vals.get("Complain", 0)),
                                                 horizontal=True, key=f"fs_{fs_tag}_Complain")
                        st.form_submit_button("Рассчитать прогноз", type="primary", use_container_width=True)

                    # Расчёт по последним значениям формы (пересчёт при любом изменении полей)
                    _inp = {"Tenure": tenure, "WarehouseToHome": 13.0, "HourSpendOnApp": hour,
                            "NumberOfAddress": address, "OrderAmountHikeFromlastYear": hike,
                            "CouponUsed": coupons, "OrderCount": orders, "DaySinceLastOrder": days,
                            "CashbackAmount": cashback, "CityTier": city,
                            "NumberOfDeviceRegistered": devices, "SatisfactionScore": satisfaction,
                            "Complain": 1 if complain == "Да" else 0,
                            "PreferredLoginDevice": login, "PreferredPaymentMode": payment,
                            "PreferedOrderCat": ordercat, "Gender": gender, "MaritalStatus": marital}
                    _row, _clips, _v, _tg_code = build_feature_row(_inp)
                    _proba = float(model.predict_proba(_row.to_frame().T)[0, 1])
                    _verdict = "Уйдёт" if _proba >= thr else "Останется"

                    m1, m2, m3 = st.columns(3)
                    m1.metric("Вероятность оттока", f"{_proba * 100:.1f}%")
                    m2.metric("Вердикт", _verdict,
                              delta="выше порога" if _proba >= thr else "ниже порога")
                    m3.metric("Порог модели", f"{thr:.2f}")

                    if _clips:
                        st.warning("Винзорирование: " + "; ".join(
                            f"{c} = {raw} → {clip} (граница IQR)" for c, raw, clip in _clips))
                    st.info(f"Автоматические признаки: группа стажа — **{_v['TenureGroup']}** "
                            f"(код {_tg_code}), «спящий» клиент — "
                            f"**{'да' if _v['IsDormant'] else 'нет'}**, кэшбэк на заказ — "
                            f"**{_v['CashbackPerOrder']:.2f}**.")

                    # --- Рекомендации по удержанию (rule-based, по значимым признакам) ---
                    recs = []
                    if satisfaction <= 2:
                        recs.append(f"SatisfactionScore = {int(satisfaction)} (низкая удовлетворённость) — приоритетная поддержка и компенсация/промокод на следующий заказ.")
                    if complain == "Да":
                        recs.append("Была жалоба — назначить персонального менеджера и закрыть обращение в приоритетном порядке.")
                    if float(tenure) <= 12:
                        recs.append(f"Tenure = {int(float(tenure))} мес. (новый клиент) — welcome-цепочка: письмо-знакомство, бонус за второй заказ, напоминание о мобильном приложении.")
                    if int(float(days)) > 7:
                        recs.append(f"DaySinceLastOrder = {int(float(days))} («спящий» клиент) — триггерная рассылка со скидкой на следующую покупку.")
                    if float(_v["CashbackPerOrder"]) < 50:
                        recs.append(f"CashbackPerOrder = {_v['CashbackPerOrder']:.2f} (низкий кэшбэк на заказ) — предложение «+10% кэшбэка на 3 месяца».")
                    if float(orders) <= 2:
                        recs.append(f"OrderCount = {int(float(orders))} (редкие заказы) — персональные подборки и бесплатная доставка для повышения частоты покупок.")
                    st.subheader("Рекомендации по удержанию")
                    if _verdict == "Уйдёт":
                        st.markdown("**Клиент приоритетный для отдела удержания.**")
                    if recs:
                        for _r in recs:
                            st.markdown(f"- {_r}")
                    else:
                        st.markdown("- Факторов риска не выявлено — достаточно базовой программы лояльности.")
                    st.caption("Рекомендации формируются автоматически по правилам на основе признаков "
                               "с наибольшим вкладом в прогноз (удовлетворённость, жалобы, стаж, активность, "
                               "кэшбэк): сначала — приоритетный вердикт, затем — конкретные маркетинговые действия.")


                    with st.expander("Значения, ушедшие в модель (введено → стандартизовано)"):
                        CAT_COLS = ["PreferredLoginDevice", "PreferredPaymentMode", "Gender",
                                    "PreferedOrderCat", "MaritalStatus"]
                        disp = []
                        for feat in meta["features"]:
                            base = feat.rsplit("_", 1)[0] if feat.startswith(tuple(CAT_COLS)) else None
                            if feat in TRAIN_SCALE:
                                disp.append((feat, f"{_v[feat]:g}", f"{_row[feat]:.3f}"))
                            elif feat in ("CityTier", "NumberOfDeviceRegistered", "SatisfactionScore",
                                          "Complain", "IsDormant"):
                                disp.append((feat, f"{int(_v[feat])}", f"{_row[feat]:g}"))
                            elif feat == "TenureGroup_ord":
                                disp.append((feat, _v["TenureGroup"], f"{_row[feat]:g}"))
                            elif feat == "id":
                                disp.append((feat, "—", f"{_row[feat]:g}"))
                            elif base is not None:
                                disp.append((feat, _v[base] if _row[feat] == 1 else "—", f"{_row[feat]:g}"))
                            else:
                                disp.append((feat, "—", f"{_row[feat]:g}"))
                        st.dataframe(pd.DataFrame(disp, columns=["Признак", "Введено", "Стандартизовано"])
                                     .set_index("Признак"), use_container_width=True)

                    # --- Прогноз по всем клиентам ---
                    st.subheader("Прогноз по всем клиентам")
                    _proba_all = model.predict_proba(X_all)[:, 1]
                    risk_df = feat_pg.copy()
                    risk_df["Вероятность оттока"] = _proba_all.round(3)
                    risk_df["Прогноз"] = np.where(_proba_all >= thr, "Уйдёт", "Останется")
                    risk_df = risk_df.sort_values("Вероятность оттока", ascending=False)
                    st.dataframe(risk_df.head(50), use_container_width=True)
                    st.caption("Показаны 50 самых рискованных клиентов. Полный список — в файле ниже.")
                    _buf = io.BytesIO()
                    risk_df.to_csv(_buf, index=False, encoding="utf-8-sig")
                    st.download_button("Скачать все прогнозы (CSV)", _buf.getvalue(),
                                       file_name="churn_predictions.csv", mime="text/csv")
        except Exception as _e:
            st.error(f"Ошибка загрузки модели: {type(_e).__name__}: {_e}")
            traceback.print_exc()


with tab_about:
    st.header("О проекте")
    st.markdown(
        "Проект: прогноз оттока клиентов интернет-магазина.\n\n"
        "- **raw** — данные «как есть» из Excel, все столбцы TEXT;\n"
        "- **cleaned** — очищенные данные (п. 3): дубликаты (по CustomerID и по совпадению "
        "признаков), пропуски, выбросы, синонимы; считаются на лету из raw, по кнопке сохраняются в схему cleaned;\n"
        "- **enriched** — обогащённые данные: вычисляемые признаки CashbackPerOrder, "
        "TenureGroup, IsDormant; считаются на лету из cleaned, по кнопке сохраняются в схему enriched;\n"
        "- **features** — матрица признаков для ML (one-hot, порядковое кодирование, "
        "стандартизация, дедупликация после кодирования), считаются на лету из enriched, "
        "по кнопке сохраняются в схему features;\n"
        "- **EDA** — разведочный анализ по сырым данным, до очистки (типизация на лету);\n"
        "- **feature store (Блок 4.1)** — offline-хранилище признаков (PostgreSQL, схема "
        "feature_store) и онлайн-хранилище (Redis, ключи churn:features:<id>); вкладка "
        "«Прогноз» по ID клиента подтягивает признаки из Redis (~0,2 мс) прямо в форму "
        "ввода, при промахе кэша — из PostgreSQL с прогревом.\n\n"
        "Стек: Python 3.11, pandas, PostgreSQL (psycopg), Streamlit.")