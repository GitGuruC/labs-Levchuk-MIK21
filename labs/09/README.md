# Лабораторная работа 9: Контролируемый эксперимент с улучшением (E01)

Проверка гипотезы `H1` о влиянии предметного словаря синонимов видеомонтажёров (`1.0-montage-slang`) на качество поиска музыкальных ассетов при фиксированных условиях (корпус `1.0-audio-assets`, `train`-IDF, k = 3).

## Навигация по артефактам

* `experiment_plan.md` — формализованная гипотеза `H1`, фиксированная конфигурация и таблица предметного словаря `v1.0`.
* `experiment_log.md` — журнал запуска `E01`, криптографические хеши `IDF` и словаря, описание окружения.
* `comparison.md` — сравнительная таблица метрик (`validation` и контрольный `test`), разбор изменившихся и неизменившихся примеров.
* `decision.md` — итоговое решение о включении улучшения в версию Alpha, границы выводов и ограничения.
* `src/run_experiment.py` — исполняемый модуль эксперимента (`tfidf` vs `tfidf+lexicon`).
* `results/` — машиночитаемые отчёты (`summary.json`, `environment.json`, `validation_baseline.csv`, `validation_improved.csv`, `validation_comparison_detail.json`, `test_final_detail.json`).

## Команды запуска

Из директории `labs/09` (требуется наличие `labs/07/src/baseline_search.py`):

* Полное воспроизведение эксперимента E01: `python src/run_experiment.py run`
* Точечное сравнение выдачи на одном запросе: `python src/run_experiment.py compare --query "тягучий подклад хоррор"`