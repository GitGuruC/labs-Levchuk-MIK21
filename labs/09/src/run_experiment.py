import argparse
import csv
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

# Подключаем базовый модуль и датасет из ЛР 7
LAB7_SRC = Path(__file__).resolve().parent.parent.parent / "07" / "src"
sys.path.insert(0, str(LAB7_SRC))

from baseline_search import (  # noqa: E402
    CONFIG as BASELINE_CONFIG,
    RAW_CATALOG,
    VALIDATION_QUERIES,
    TfidfBaselineRetriever,
    evaluate_query,
    tokenize,
)

# Единственный изменяемый фактор в ЛР 9: предметный словарь синонимов видеомонтажёров (v1.0)
# Составлен по итогам анализа ошибок validation в ЛР 8 (без подглядывания в test)
LEXICON_VERSION = "1.0-montage-slang"
AUDIO_SYNONYM_LEXICON_V1: dict[str, str] = {
    "подклад": "пэд",
    "хоррор": "мрачный",
    "чилл": "расслабленный",
    "кач": "бит",
    "релакс": "спокойный",
    "триллер": "тревожный",
    "симфония": "оркестр",
    "синт": "синтезатор",
    "танцпол": "танцевальный",
    "кантри": "банджо",
    "веселый": "радостная",
    "родес": "электропиано",
    "медитативный": "спокойный",
    "пиццикато": "струнные",
}

# Независимый набор запросов для финальной оценки на test split (TRK-031 .. TRK-045)
# Не использовался ни при проектировании словаря, ни при выборе решения
TEST_QUERIES = [
    # Буквальные запросы (7 шт.)
    {"query_id": "T-01", "segment": "literal", "text": "темный космический синтезатор", "target_category": "ambient", "target_mood": "dark"},
    {"query_id": "T-02", "segment": "literal", "text": "уютный лоуфай инструментал", "target_category": "hiphop", "target_mood": "calm"},
    {"query_id": "T-03", "segment": "literal", "text": "тревожные виолончели саспенс", "target_category": "cinematic", "target_mood": "dark"},
    {"query_id": "T-04", "segment": "literal", "text": "быстрый танцевальный техно", "target_category": "techno", "target_mood": "bright"},
    {"query_id": "T-05", "segment": "literal", "text": "радостный быстрый банджо", "target_category": "folk", "target_mood": "bright"},
    {"query_id": "T-06", "segment": "literal", "text": "спокойный воздушный пэд", "target_category": "ambient", "target_mood": "calm"},
    {"query_id": "T-07", "segment": "literal", "text": "нежная кинотема струнные", "target_category": "cinematic", "target_mood": "calm"},
    # Синонимические запросы монтажёров (7 шт.)
    {"query_id": "T-08", "segment": "synonym", "text": "хоррор синт гул", "target_category": "ambient", "target_mood": "dark"},
    {"query_id": "T-09", "segment": "synonym", "text": "чилл кач бас", "target_category": "hiphop", "target_mood": "calm"},
    {"query_id": "T-10", "segment": "synonym", "text": "триллер симфония напряжение", "target_category": "cinematic", "target_mood": "dark"},
    {"query_id": "T-11", "segment": "synonym", "text": "танцпол арпеджиатор синт", "target_category": "techno", "target_mood": "bright"},
    {"query_id": "T-12", "segment": "synonym", "text": "веселый кантри ритм", "target_category": "folk", "target_mood": "bright"},
    {"query_id": "T-13", "segment": "synonym", "text": "релакс родес подклад", "target_category": "ambient", "target_mood": "calm"},
    {"query_id": "T-14", "segment": "synonym", "text": "пиццикато гитара мелодия", "target_category": "cinematic", "target_mood": "calm"},
]

EXPERIMENT_CONFIG = {
    "experiment_id": "E01",
    "baseline_model": "tfidf",
    "candidate_model": "tfidf+lexicon",
    "data_version": BASELINE_CONFIG["dataset_version"],
    "lexicon_version": LEXICON_VERSION,
    "random_seed": BASELINE_CONFIG["random_seed"],
    "top_k": BASELINE_CONFIG["top_k"],
    "selection_split": "validation",
    "final_split": "test",
    "changed_factor": "query_token_normalization_only",
}


class LexiconExpandedRetriever(TfidfBaselineRetriever):
    """
    Кандидат для ЛР 9: наследует 100% логики TF-IDF, IDF (из train) и tie-break из baseline,
    изменяя ТОЛЬКО нормализацию токенов запроса через фиксированный словарь синонимов.
    """

    def __init__(self, synonym_map: dict[str, str]):
        super().__init__()
        self.synonym_map = synonym_map

    def normalize_query_text(self, query_text: str) -> str:
        tokens = tokenize(query_text)
        normalized_tokens = [self.synonym_map.get(tok, tok) for tok in tokens]
        return " ".join(normalized_tokens)

    def search(self, query_text: str, top_k: int = 3) -> list[tuple[str, float]]:
        expanded_query = self.normalize_query_text(query_text)
        return super().search(expanded_query, top_k=top_k)


def compute_sha256(obj: object) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def evaluate_split(
    retriever: TfidfBaselineRetriever,
    docs: list[dict],
    queries: list[dict],
    k: int = 3,
) -> tuple[list[dict], list[dict]]:
    """Оценивает модель на заданном split и возвращает детализацию по запросам и сводку."""
    retriever.index_documents(docs)
    valid_ids = {d["track_id"] for d in docs}

    detailed = []
    for q in queries:
        hits = retriever.search(q["text"], top_k=k)
        unauthorized = sum(1 for tid, _ in hits if tid not in valid_ids)
        metrics = evaluate_query(hits, docs, q["target_category"], q["target_mood"], k=k)
        normalized_preview = (
            retriever.normalize_query_text(q["text"])
            if isinstance(retriever, LexiconExpandedRetriever)
            else " ".join(tokenize(q["text"]))
        )
        detailed.append({
            "query_id": q["query_id"],
            "segment": q["segment"],
            "category": q["target_category"],
            "query": q["text"],
            "normalized_query": normalized_preview,
            "target": f"{q['target_category']} / {q['target_mood']}",
            "retrieved_ids": [tid for tid, _ in hits],
            "scores": [score for _, score in hits],
            "grades": metrics["grades"],
            "ndcg_at_3": metrics["ndcg_at_k"],
            "recall_at_3": metrics["recall_at_k"],
            "unauthorized_hits": unauthorized,
        })

    def agg(rows: list[dict], seg_name: str) -> dict:
        n = len(rows)
        return {
            "segment": seg_name,
            "queries_count": n,
            "mean_ndcg_at_3": round(sum(r["ndcg_at_3"] for r in rows) / n, 4) if n else 0.0,
            "mean_recall_at_3": round(sum(r["recall_at_3"] for r in rows) / n, 4) if n else 0.0,
            "unauthorized_total": sum(r["unauthorized_hits"] for r in rows),
        }

    summary = [
        agg([r for r in detailed if r["segment"] == "literal"], "literal"),
        agg([r for r in detailed if r["segment"] == "synonym"], "synonym"),
        agg(detailed, "all"),
    ]
    return detailed, summary


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_all(base_dir: Path, author: str) -> None:
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    train_docs = [d for d in RAW_CATALOG if d["split"] == "train"]
    val_docs = [d for d in RAW_CATALOG if d["split"] == "validation"]
    test_docs = [d for d in RAW_CATALOG if d["split"] == "test"]

    # 1. Инициализируем обе модели строго на train_docs (одинаковый словарь IDF)
    baseline = TfidfBaselineRetriever()
    baseline.fit(train_docs)

    candidate = LexiconExpandedRetriever(AUDIO_SYNONYM_LEXICON_V1)
    candidate.fit(train_docs)

    idf_hash = compute_sha256(baseline.idf)
    assert idf_hash == compute_sha256(candidate.idf), "Хеш IDF должен быть идентичен!"

    # 2. Сравнение на validation
    val_base_detail, val_base_summary = evaluate_split(baseline, val_docs, VALIDATION_QUERIES, k=3)
    val_cand_detail, val_cand_summary = evaluate_split(candidate, val_docs, VALIDATION_QUERIES, k=3)

    val_comparison = []
    for b_row, c_row in zip(val_base_detail, val_cand_detail):
        val_comparison.append({
            "query_id": b_row["query_id"],
            "segment": b_row["segment"],
            "category": b_row["category"],
            "query": b_row["query"],
            "normalized_query": c_row["normalized_query"],
            "baseline_hits": b_row["retrieved_ids"],
            "candidate_hits": c_row["retrieved_ids"],
            "baseline_grades": b_row["grades"],
            "candidate_grades": c_row["grades"],
            "baseline_ndcg": b_row["ndcg_at_3"],
            "candidate_ndcg": c_row["ndcg_at_3"],
            "delta_ndcg": round(c_row["ndcg_at_3"] - b_row["ndcg_at_3"], 4),
            "baseline_recall": b_row["recall_at_3"],
            "candidate_recall": c_row["recall_at_3"],
        })

    # 3. Финальная проверка на независимом test split (после фиксации решения)
    test_base_detail, test_base_summary = evaluate_split(baseline, test_docs, TEST_QUERIES, k=3)
    test_cand_detail, test_cand_summary = evaluate_split(candidate, test_docs, TEST_QUERIES, k=3)

    # 4. Сохранение артефактов
    save_csv(results_dir / "validation_baseline.csv", val_base_summary)
    save_csv(results_dir / "validation_improved.csv", val_cand_summary)
    (results_dir / "validation_comparison_detail.json").write_text(
        json.dumps(val_comparison, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (results_dir / "test_final_detail.json").write_text(
        json.dumps(
            {
                "test_baseline_summary": test_base_summary,
                "test_candidate_summary": test_cand_summary,
                "test_candidate_queries": test_cand_detail,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    env_info = {
        "run_timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "author": author,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "idf_sha256": idf_hash,
        "lexicon_sha256": compute_sha256(AUDIO_SYNONYM_LEXICON_V1),
        "config": EXPERIMENT_CONFIG,
    }
    (results_dir / "environment.json").write_text(
        json.dumps(env_info, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summary_payload = {
        "experiment_id": "E01",
        "idf_sha256": idf_hash,
        "validation_baseline": val_base_summary,
        "validation_candidate": val_cand_summary,
        "test_baseline": test_base_summary,
        "test_candidate": test_cand_summary,
    }
    (results_dir / "summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"=== Experiment E01 Completed | IDF SHA-256: {idf_hash} ===")
    print("\n[VALIDATION] Baseline vs Candidate (tfidf+lexicon):")
    for b, c in zip(val_base_summary, val_cand_summary):
        delta = c["mean_ndcg_at_3"] - b["mean_ndcg_at_3"]
        print(
            f"  {b['segment']:8s} (n={b['queries_count']:2d}) | "
            f"NDCG@3: {b['mean_ndcg_at_3']:.4f} -> {c['mean_ndcg_at_3']:.4f} ({delta:+.4f}) | "
            f"Recall@3: {b['mean_recall_at_3']:.4f} -> {c['mean_recall_at_3']:.4f}"
        )

    print("\n[TEST - Final Check] Baseline vs Candidate (tfidf+lexicon):")
    for b, c in zip(test_base_summary, test_cand_summary):
        delta = c["mean_ndcg_at_3"] - b["mean_ndcg_at_3"]
        print(
            f"  {b['segment']:8s} (n={b['queries_count']:2d}) | "
            f"NDCG@3: {b['mean_ndcg_at_3']:.4f} -> {c['mean_ndcg_at_3']:.4f} ({delta:+.4f}) | "
            f"Recall@3: {b['mean_recall_at_3']:.4f} -> {c['mean_recall_at_3']:.4f}"
        )


def compare_single_query(query_text: str) -> None:
    """Показывает разницу выдачи baseline и candidate на одном запросе по всему каталогу."""
    train_docs = [d for d in RAW_CATALOG if d["split"] == "train"]
    baseline = TfidfBaselineRetriever()
    baseline.fit(train_docs)
    baseline.index_documents(RAW_CATALOG)

    candidate = LexiconExpandedRetriever(AUDIO_SYNONYM_LEXICON_V1)
    candidate.fit(train_docs)
    candidate.index_documents(RAW_CATALOG)

    print(f"Исходный запрос:      '{query_text}'")
    print(f"После словаря (v1.0): '{candidate.normalize_query_text(query_text)}'")
    print(f"Baseline top-3:       {baseline.search(query_text, top_k=3)}")
    print(f"Candidate top-3:      {candidate.search(query_text, top_k=3)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lab 9 Controlled Experiment: TF-IDF + Synonym Lexicon")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_p = subparsers.add_parser("run", help="Run full controlled experiment on validation and test")
    run_p.add_argument("--author", type=str, default="Автор проекта", help="Author name for experiment log")

    cmp_p = subparsers.add_parser("compare", help="Compare baseline vs candidate on a single query")
    cmp_p.add_argument("--query", type=str, required=True, help="Query string to inspect")

    args = parser.parse_args()
    project_root = Path(__file__).resolve().parent.parent

    if args.command == "run":
        run_all(project_root, author=args.author)
    elif args.command == "compare":
        compare_single_query(args.query)