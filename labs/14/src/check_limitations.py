import json
import sys
from pathlib import Path

# Подключаем движок Alpha из ЛР 13
LABS_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(LABS_DIR / "13" / "src"))

from alpha_demo_server import AlphaDemonstratorEngine  # noqa: E402


def run_limitation_checks(project_root: Path) -> None:
    results_dir = project_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    runtime_dir = project_root / "runtime"

    engine_normal = AlphaDemonstratorEngine(runtime_dir=runtime_dir, simulate_failure=False)
    engine_fallback = AlphaDemonstratorEngine(runtime_dir=runtime_dir, simulate_failure=True)

    checks = [
        {
            "case_id": "LIM-01",
            "category": "unknown_language",
            "description": "Англоязычный запрос вне русскоязычного словаря и корпуса",
            "mode": "normal (tfidf+lexicon)",
            "query": "dark ambient synth",
            "engine": engine_normal,
        },
        {
            "case_id": "LIM-02",
            "category": "fallback_slang_loss",
            "description": "Профессиональный сленг монтажёра при отключении словаря (--simulate-failure)",
            "mode": "fallback (tfidf)",
            "query": "тягучий подклад хоррор",
            "engine": engine_fallback,
        },
        {
            "case_id": "LIM-03",
            "category": "negation_blindness",
            "description": "Отрицание «не»: мешок слов игнорирует частицу и выводит мрачные синтезаторы в топ",
            "mode": "normal (tfidf+lexicon)",
            "query": "не мрачный синтезатор бас",
            "engine": engine_normal,
        },
        {
            "case_id": "LIM-04",
            "category": "morphology_inflection",
            "description": "Косвенный падеж/множественное число без лемматизации («хорроры», «синты»)",
            "mode": "normal (tfidf+lexicon)",
            "query": "тягучие подклады хорроров",
            "engine": engine_normal,
        },
        {
            "case_id": "LIM-05",
            "category": "incomplete_synonym_coverage",
            "description": "Синоним переведён, но целевой трек в validation описан другим эпитетом (Q-11)",
            "mode": "normal (tfidf+lexicon)",
            "query": "драйв танцпол синт",
            "engine": engine_normal,
        },
    ]

    recorded = []
    for item in checks:
        code, resp = item["engine"].search({"query": item["query"]})
        top_tracks = [
            {
                "track_id": r["track_id"],
                "category": r["category"],
                "mood": r["mood"],
                "score": r["score"],
                "matched_tokens": r["matched_tokens"],
            }
            for r in resp.get("results", [])
        ]
        recorded.append({
            "case_id": item["case_id"],
            "category": item["category"],
            "description": item["description"],
            "mode": item["mode"],
            "query": item["query"],
            "normalized_query": resp.get("normalized_query"),
            "http_status": code,
            "status": resp.get("status"),
            "top_results": top_tracks,
        })
        ids_preview = [t["track_id"] for t in top_tracks]
        print(f"{item['case_id']} ({item['category']:27s}) | status={resp.get('status'):10s} | tracks={ids_preview}")

    out_path = results_dir / "limitation_examples.json"
    out_path.write_text(json.dumps(recorded, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nПримеры ограничений сохранены в: {out_path}")


if __name__ == "__main__":
    run_limitation_checks(Path(__file__).resolve().parent.parent)