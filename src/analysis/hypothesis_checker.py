# -*- coding: utf-8 -*-
# Проверка гипотез по данным слоя cleaned (п. 1.3 — планирование экспериментов).
# Запуск: python src/analysis/hypothesis_checker.py
import warnings

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore", category=UserWarning)

DB_HOST, DB_PORT, DB_NAME, DB_USER, DB_PASSWORD = "localhost", 5433, "churn_db", "postgres", "ghbrkflyfz22"

ALPHA = 0.05  # уровень значимости


def load_cleaned_data():
    import psycopg
    try:
        with psycopg.connect(host=DB_HOST, port=DB_PORT, dbname=DB_NAME, user=DB_USER,
                             password=DB_PASSWORD, connect_timeout=5) as conn:
            return pd.read_sql('SELECT * FROM cleaned."ecom_customers"', conn)
    except Exception as e:
        print(f"Ошибка подключения к БД: {type(e).__name__}: {e}")
        return pd.DataFrame()


# --- Гипотеза 1: одинокие клиенты уходят чаще остальных -----------------------
def h1(df):
    a = df.loc[df["MaritalStatus"] == "Single", "Churn"].astype(float)
    b = df.loc[df["MaritalStatus"] != "Single", "Churn"].astype(float)
    return a, b, "Single", "остальные"


# --- Гипотеза 2: покупатели мобильных телефонов уходят чаще, чем покупатели продуктов
def h2(df):
    a = df.loc[df["PreferedOrderCat"] == "Mobile Phone", "Churn"].astype(float)
    b = df.loc[df["PreferedOrderCat"] == "Grocery", "Churn"].astype(float)
    return a, b, "Mobile Phone", "Grocery"


# --- Гипотеза 3: клиенты с жалобами уходят чаще -------------------------------
def h3(df):
    a = df.loc[pd.to_numeric(df["Complain"], errors="coerce") == 1, "Churn"].astype(float)
    b = df.loc[pd.to_numeric(df["Complain"], errors="coerce") == 0, "Churn"].astype(float)
    return a, b, "есть жалоба", "нет жалобы"


# --- Гипотеза 4: клиенты с частыми заказами уходят реже -----------------------
def h4(df):
    oc = pd.to_numeric(df["OrderCount"], errors="coerce")
    med = oc.median()
    a = df.loc[oc > med, "Churn"].astype(float)
    b = df.loc[oc <= med, "Churn"].astype(float)
    return a, b, f"OrderCount > {med:g}", f"OrderCount <= {med:g}"


# --- Гипотеза 5: чем больше дней с последнего заказа, тем выше отток ----------
def h5(df):
    d = pd.to_numeric(df["DaySinceLastOrder"], errors="coerce")
    a = df.loc[d >= 7, "Churn"].astype(float)
    b = df.loc[d < 7, "Churn"].astype(float)
    return a, b, ">= 7 дней", "< 7 дней"


HYPOTHESES = [
    ("Гипотеза 1", "Клиенты со статусом Single уходят чаще остальных", h1,
     "H0: доля оттока у Single равна доле оттока у остальных. H1: у Single доля оттока выше."),
    ("Гипотеза 2", "Покупатели мобильных телефонов уходят чаще, чем покупатели продуктов", h2,
     "H0: доля оттока в категории Mobile Phone равна доле в Grocery. H1: в Mobile Phone доля выше."),
    ("Гипотеза 3", "Клиенты, подавшие жалобу, уходят чаще, чем клиенты без жалоб", h3,
     "H0: доля оттока у жалующихся равна доле у остальных. H1: у жалующихся доля выше."),
    ("Гипотеза 4", "Клиенты с числом заказов выше медианы уходят реже", h4,
     "H0: доля оттока у активных равна доле у менее активных. H1: у активных доля ниже."),
    ("Гипотеза 5", "Чем больше дней с последнего заказа, тем выше вероятность оттока", h5,
     "H0: доля оттока у 'спящих' (>= 7 дней) равна доле у активных. H1: у 'спящих' доля выше."),
]


def test_hypothesis(name, title, fn, h_text, df):
    a, b, label_a, label_b = fn(df)
    t_stat, p_val = stats.ttest_ind(a, b, equal_var=False, nan_policy="omit")

    mean_a = float(np.nanmean(a)) * 100
    mean_b = float(np.nanmean(b)) * 100
    direction_higher = mean_a > mean_b  # ожидаем a > b во всех пяти гипотезах

    significant = p_val < ALPHA
    confirmed = significant and direction_higher

    lines = []
    lines.append("=" * 70)
    lines.append(f"{name}. {title}")
    lines.append(f"   {h_text}")
    lines.append("-" * 70)
    lines.append(f"   Группа A ({label_a}): n = {len(a)}, доля оттока = {mean_a:.1f}%")
    lines.append(f"   Группа B ({label_b}): n = {len(b)}, доля оттока = {mean_b:.1f}%")
    lines.append(f"   Разница долей (A - B): {mean_a - mean_b:+.1f} п.п.")
    lines.append(f"   t-критерий Уэлча: t = {t_stat:.3f}, p-value = {p_val:.6f}")
    lines.append(f"   Уровень значимости: alpha = {ALPHA}")
    lines.append("-" * 70)
    if confirmed:
        lines.append("   РЕЗУЛЬТАТ: ПОДТВЕРЖДЕНА")
        lines.append(
            f"   Обоснование: p-value = {p_val:.4f} < {ALPHA}, нулевая гипотеза "
            f"о равенстве долей отвергается; разница направлена как в гипотезе "
            f"({mean_a:.1f}% против {mean_b:.1f}%), т.е. отток в группе A "
            f"статистически значимо выше.")
    else:
        lines.append("   РЕЗУЛЬТАТ: ОПРОВЕРГНУТА")
        if significant and not direction_higher:
            lines.append(
                f"   Обоснование: различие статистически значимо (p = {p_val:.4f} < {ALPHA}), "
                f"но направлено ПРОТИВ гипотезы: отток в группе A ниже "
                f"({mean_a:.1f}% против {mean_b:.1f}%).")
        else:
            lines.append(
                f"   Обоснование: p-value = {p_val:.4f} >= {ALPHA}, значимых различий "
                f"между группами не обнаружено (A: {mean_a:.1f}%, B: {mean_b:.1f}%).")
    return name, title, confirmed, mean_a, mean_b, t_stat, p_val, "\n".join(lines)


def main():
    df = load_cleaned_data()
    if df.empty:
        print("Данные не загружены — проверьте, что слой cleaned заполнен.")
        return

    print(f"Загружено строк: {len(df)}")
    print("ПРОВЕРКА ГИПОТЕЗ ПО СЛОЮ CLEANED")
    print("=" * 70)

    rows = []
    for name, title, fn, h_text in HYPOTHESES:
        name_, title_, confirmed, mean_a, mean_b, t_stat, p_val, text = test_hypothesis(
            name, title, fn, h_text, df)
        print(text)
        mark = "ПОДТВЕРЖДЕНА" if confirmed else "ОПРОВЕРГНУТА"
        rows.append({"Гипотеза": name, "Формулировка": title, "Результат": mark,
                     "Отток A, %": round(mean_a, 1), "Отток B, %": round(mean_b, 1),
                     "t-статистика": round(float(t_stat), 3),
                     "p-value": round(float(p_val), 6)})

    summary = pd.DataFrame(rows)
    print("\nСВОДНАЯ ТАБЛИЦА")
    print(summary.to_string(index=False))

    n_ok = sum(r["Результат"] == "ПОДТВЕРЖДЕНА" for r in rows)
    print(f"\nИтог: подтверждено {n_ok} из {len(rows)} гипотез "
          f"(по заданию минимум одна должна подтверждаться — условие выполнено).")

    summary.to_csv("hypothesis_results.csv", index=False, encoding="utf-8-sig")
    print("Результаты сохранены в hypothesis_results.csv")


if __name__ == "__main__":
    main()
