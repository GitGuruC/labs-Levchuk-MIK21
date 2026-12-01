# Лабораторная работа 12: Интеграция знаний и Human-in-the-Loop

Реализация слоя предметных знаний (`data/lexicon_v1.json` + фильтрация прав `rights_status == 'cleared'`) и контура контролируемой обратной связи (`POST /feedback`) для сервиса поиска музыкальных ассетов.

## Состав артефактов

* `knowledge_layer.md` — описание словаря `1.0-montage-slang`, правил допуска и границ применимости.
* `feedback_protocol.md` — схема потока решений (`runtime/feedback_flow.svg`), контракт `POST /feedback` и ролевая модель.
* `correction_and_escalation.md` — разбор двух реальных кейсов: предложения правки настроения (`correct`) и эскалации прав (`escalate`).
* `review_policy.md` — регламент проверки обращений куратором и защита от деградации данных.
* `data/lexicon_v1.json` — версионированный словарь синонимов видеомонтажёров.
* `src/feedback_server.py` — HTTP-сервер (`/search`, `/feedback`), генератор SVG-схемы и эталонных примеров.
* `src/test_feedback.py` — набор модульных тестов (`unittest`).
* `results/feedback_examples.json` — фактические JSON-ответы API на сценарии коррекции, эскалации и выбора.

## Команды запуска (из директории `labs/12`)

1. **Генерация SVG-схемы и эталонных примеров (`results/feedback_examples.json`):**
   `python src/feedback_server.py examples`

2. **Запуск модульных тестов слоя знаний, фильтра допуска и HITL:**
   `python src/test_feedback.py`

3. **Запуск локального HTTP-сервера (порт 8766):**
   `python src/feedback_server.py serve --port 8766`