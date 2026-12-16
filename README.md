# Customer Churn Prediction Project

Автор: Широбокова Светлана Николаевна

Система прогнозирования оттока клиентов (Customer Churn) для телеком-оператора. Проект включает в себя полный цикл ML-пайплайна: от извлечения признаков (Feature Store) до предоставления прогнозов через REST API.

## 🛠 Стек технологий

- **Язык:** Python 3.9+
- **ML:** scikit-learn, pandas, numpy
- **API:** FastAPI
- **Feature Store:** Кастомная реализация на базе Redis + SQL (ETL)
- **Контейнеризация:** Docker, Docker Compose
- **Тестирование:** pytest
- **Асинхронность:** asyncio (Kafka consumer, Redis)

## 📂 Структура проекта

1. **Корневые файлы** — настройки и документация:
   - `docker-compose.yml` — оркестрация сервисов (приложение, БД, Redis, Kafka).
   - `requirements.txt` и `requirements-api.txt` — зависимости Python.
   - `.env.example` — шаблон переменных окружения.
   - `README.md` — описание проекта и инструкции.

2. **`api/` — REST API на FastAPI`:
   - `main.py` — точка входа, регистрация роутов.
   - `predictor.py` — логика предсказания оттока и загрузка модели.
   - `schemas.py` — Pydantic‑модели для валидации запросов и ответов.

3. **`feature_store/` — Feature Store и ETL‑логика`:
   - `etl_feature_store.py` — основной ETL‑скрипт для подготовки признаков.
   - `feature_api.py` — эндпоинты для получения признаков по ID клиента.
   - `feature_store.sql` — SQL‑схемы и миграции.
   - `kafka_consumer.py` и `kafka_producer.py` — работа с потоками событий.
   - `materialize_to_redis.py` — сохранение признаков в Redis.
   - `web_scraping_enrich.py` — обогащение данных через скрапинг.

4. **`data/` — данные`:
   - Пример датасета (sample dataset) для локального запуска и тестов.

5. **`tests/` — тесты`:
   - `conftest.py` — фикстуры pytest (подключение к тестовым сервисам).
   - `test_predictor.py` — юнит‑тесты логики предсказания.

## 🚀 Быстрый старт

### Шаг 1: Поднять инфраструктуру (PostgreSQL, Redis, Kafka)

```bash
docker-compose up -d

