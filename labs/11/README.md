# Минимальный ML-компонент поиска музыкальных ассетов (ЛР 11)

Локальный поисковый модуль и HTTP-сервер (`AudioSearchComponent`) с явным контрактом, валидацией входов, резервным режимом `fallback` и внешней конфигурацией без секретов.

## Требования и установка

* **Рабочая директория:** `labs/11` (рядом должны находиться папки `labs/07` и `labs/09` с базовым кодом и датасетом).
* **Версия Python:** `Python 3.10+` (проверено на `Python 3.12.0`).
* **Внешние зависимости:** отсутствуют (используется исключительно стандартная библиотека Python; внешние API и ключи не требуются).

## Конфигурация и файлы модуля

* `config.json` — параметры сервиса (`top_k=3`, `max_query_chars=200`, `max_body_bytes=4096`, `model="tfidf+lexicon"`, `model_version="1.0"`, `allowed_splits=["train", "validation"]`). Секреты отсутствуют.
* `src/search_module.py` — ядро компонента (валидация контракта, нормализация по словарю `1.0-montage-slang`, TF-IDF ранжирование, режим `fallback`).
* `src/server.py` — локальный HTTP-сервер (`POST /search`, `GET /health`) и генератор фактических примеров.
* `src/test_module.py` — набор из 10 модульных и интеграционных тестов (`unittest`).
* `contract.md` — формальный контракт API, статусы и коды ошибок.
* `cases.md` — таблица сложных входов и результатов тестирования.
* `results/api_examples.json` — фактические JSON-ответы модуля на 8 тестовых сценариев.

## Команды запуска и проверки

Все команды выполняются из папки `labs/11`:

1. **Запуск всех 10 модульных и HTTP-интеграционных тестов:**
   `python src/test_module.py`
   *Ожидаемый результат:* `Ran 10 tests ... OK`.

2. **Воспроизведение 8 контрольных сценариев и сохранение `results/api_examples.json`:**
   `python src/server.py examples`
   *Ожидаемый результат:* вывод статусов по всем 8 кейсам (`200 ok`, `200 fallback`, `200 no_matches`, `400 error`) и обновление `results/api_examples.json`.

3. **Запуск локального HTTP-сервера (порт 8765):**
   `python src/server.py serve --port 8765`
   *(Остановка сервера: `Ctrl + C`)*.

4. **Отправка тестового HTTP-запроса из второго окна PowerShell:**
   `$body = @{query='тягучий подклад хоррор'} | ConvertTo-Json`
   `$bytes = [Text.Encoding]::UTF8.GetBytes($body)`
   `Invoke-RestMethod -Uri 'http://127.0.0.1:8765/search' -Method Post -ContentType 'application/json; charset=utf-8' -Body $bytes`