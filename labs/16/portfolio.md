# Портфолио проекта (Инвентаризация ЛР 1–15)

Сводная навигация по всем выполненным работам курса (автор: **Левчук**).
* **Этап 1 (ЛР 1–6 — методологическая и учебно-практическая база):** отработка проектного управления, полного цикла `CRISP-DM` и стандартов подготовки данных (`Data Card`, `EDA`, оценка согласия разметки $\kappa$).
* **Этап 2 (ЛР 7–15 — собственный сквозной проект `AudioNavigator Alpha 1.0`):** проектирование, эксперименты, локальный HTTP API, контур Human-in-the-Loop, Model Card и UX-проверка для сервиса подбора музыкальных ассетов видеомонтажёрам (`1.0-audio-assets`, 45 треков).

| ЛР | Этап и содержание работы | Подтверждающий артефакт / ссылка | Статус |
|---|---|---|---|
| **1** | Проектный план, постановка цели (классификация категории и прогнозирование периода публикации новости), метрики | `лаба1.docx` (Левчук) | Исторический (Этап 1) |
| **2** | Проектные роли, три контура продуктовой аналитики и план работы в GitHub | `лааба2.docx` (Левчук) | Исторический (Этап 1) |
| **3** | Полный цикл анализа данных по методологии **CRISP-DM** на датасете `winequalityN.csv` (`RandomForestClassifier`, экспорт `.pkl`) | Google Colab ноутбук ЛР 3 (`12wzWj6YUYv4wHlsibXMf_uH8uVaRrTiM`) | Исторический (Этап 1) |
| **4** | Освоение стандарта реестра источников, схемы данных, `Data Card v1` и группового `split` на учебном демо-наборе курса (36/42 макетов) | Google Colab ноутбук ЛР 4 (`1mziMuwYv8UyDsCcRhi3EbVis1ReUSFJ7`) | Методологический образец |
| **5** | Разведочный анализ (EDA), построение 6 визуализаций и таблиц проверки качества на учебном демо-наборе | Google Colab ноутбук ЛР 5 (`1yAiMkht-QI-EktuGmRGFCCrJXKwFnl6L`) | Методологический образец |
| **6** | Инструкция разметчика, расчёт коэффициента согласия Коэна ($\kappa = 0,6667$) и контроль утечек `train-IDF` на учебном демо-наборе | Google Colab ноутбук ЛР 6 (`1z-jWU0f5aoCUqUco4F9udDuc6Jgm12Yn`) | Методологический образец |
| **7** | Собственный `TF-IDF` Baseline на корпусе музыкальных ассетов `1.0-audio-assets` (45 треков) | `labs/07/src/baseline_search.py` (`NDCG@3 = 0,4391`, `Recall@3 = 0,5000`) | Актуальный (Fallback) |
| **8** | Спецификация метрик и таксономия ошибок (расхождение сленга монтажёров) | `labs/08/` (формулировка гипотезы `H1` по словарю синонимов) | Исторический |
| **9** | Контролируемый эксперимент `E01` (`TF-IDF + 1.0-montage-slang`, 14 пар синонимов) | `labs/09/src/run_experiment.py`, `decision.md`, `results/summary.json` (`val NDCG@3 = 0,8244`, `test = 0,7507`) | Актуальный |
| **10** | Архитектура Alpha-версии и `ADR-01` (автономный локальный стек без внешних API) | `labs/10/architecture_matrix.md`, `architecture.md`, `architecture_decision.md`, `src/alpha_service.py` | Актуальный |
| **11** | Минимальный ML-компонент, контракт HTTP API и 10 модульных/интеграционных тестов | `labs/11/src/server.py`, `src/search_module.py`, `src/test_module.py`, `contract.md`, `results/api_examples.json` | Актуальный |
| **12** | Слой предметных знаний (`lexicon_v1.json`) и протокол Human-in-the-Loop (`POST /feedback`) | `labs/12/src/feedback_server.py`, `feedback_protocol.md`, `results/feedback_examples.json` | Актуальный |
| **13** | Сквозной Alpha-демонстратор (`--simulate-failure`) и автоматическая запись протокола | `labs/13/src/alpha_demo_server.py`, `src/record_demo.py`, `results/walkthrough.json`, `walkthrough.cast` | Актуальный |
| **14** | Паспорт модели (`Model Card v1.0`), риск-реестр (`RK1`–`RK7`) и тесты деградации | `labs/14/model_card.md`, `risk_register.md`, `src/check_limitations.py`, `results/limitation_examples.json` | Актуальный |
| **15** | Пользовательская проверка (симуляция 4 сессий `E1`–`E4`), `Backlog` (`BL-01`–`BL-04`) и риск `RK8` | `labs/15/research_protocol.md`, `simulated_notes.md`, `research_findings.md`, `documentation_update.md` | Актуальный |