# Customer Churn Prediction Project

Автор: Широбокова Светлана Николаевна

Система прогнозирования оттока клиентов (Customer Churn) для телеком-оператора. Проект включает полный цикл ML-пайплайна: извлечение признаков (Feature Store), обучение модели и предоставление прогнозов через REST API.

## Стек технологий

- **Язык:** Python 3.9+
- **ML:** scikit-learn, pandas, numpy
- **API:** FastAPI
- **Feature Store:** кастомная реализация на базе Redis + SQL (ETL)
- **Контейнеризация:** Docker, Docker Compose
- **Тестирование:** pytest
- **Асинхронность:** asyncio (Kafka consumer, Redis)

## Структура проекта

1. **Корневые файлы** — настройки и документация:
   - `docker-compose.yml` — оркестрация сервисов (PostgreSQL, Redis, Kafka).
   - `requirements.txt` и `requirements-api.txt` — зависимости Python.
   - `.env.example` — шаблон переменных окружения.
   - `README.md` — описание проекта и инструкции.

2. **`api/` — REST API на FastAPI**:
   - `main.py` — точка входа, регистрация роутов.
   - `predictor.py` — логика предсказания оттока и загрузка модели.
   - `schemas.py` — Pydantic-модели для валидации запросов и ответов.

3. **`feature_store/` — Feature Store и ETL-логика**:
   - `etl_feature_store.py` — основной ETL-скрипт для подготовки признаков.
   - `feature_api.py` — эндпоинты для получения признаков по ID клиента.
   - `feature_store.sql` — SQL-схемы и миграции.
   - `kafka_consumer.py` и `kafka_producer.py` — работа с потоками событий.
   - `materialize_to_redis.py` — сохранение признаков в Redis.
   - `web_scraping_enrich.py` — обогащение данных через скрапинг.

4. **`data/` — данные**:
   - Пример датасета (sample dataset) для локального запуска и тестов.

5. **`tests/` — тесты**:
   - `conftest.py` — фикстуры pytest (подключение к тестовым сервисам).
   - `test_predictor.py` — юнит-тесты логики предсказания.

## Быстрый старт

### Шаг 1: Поднять инфраструктуру (PostgreSQL, Redis, Kafka)

Сервисы БД и брокера сообщений запускаются через Docker Compose:

```
docker-compose up -d
```

### Шаг 2: Настроить окружение и зависимости

Создай и активируй виртуальное окружение, установи зависимости.

Для Windows (PowerShell / CMD):

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-api.txt
```

Для macOS / Linux:

```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-api.txt
```

Скопируй файл `.env.example` в `.env` и укажи параметры подключения к БД:

```
copy .env.example .env
```

Отредактируй `.env`, заполнив значения для `DB_HOST`, `DB_PORT`, `DB_USER`, `DB_PASSWORD`, `DB_NAME` и других переменных.

### Шаг 3: Запустить API

Запусти FastAPI-приложение через uvicorn:

```
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

API будет доступно по адресу: `http://localhost:8000`, документация Swagger — `/docs`.

## Тестирование

Для запуска всех тестов используй pytest:

```
pytest
```

Для запуска с подробным выводом (если тесты падают):

```
pytest -v
```

## Feature Store

В проекте реализована кастомная логика Feature Store:

1. **ETL:** скрипты в `feature_store/` загружают данные и материализуют признаки в Redis.
2. **API:** `feature_store/feature_api.py` предоставляет эндпоинты для получения признаков по ID клиента.
3. **Использование:** модель в `api/predictor.py` запрашивает признаки перед предсказанием.

## Лицензия

Проект распространяется под лицензией MIT.
