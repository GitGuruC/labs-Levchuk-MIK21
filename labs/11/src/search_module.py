import json
import sys
from pathlib import Path

# Подключаем базовые компоненты из ЛР 7 и ЛР 9
LABS_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(LABS_DIR / "07" / "src"))
sys.path.insert(0, str(LABS_DIR / "09" / "src"))

from baseline_search import RAW_CATALOG, TfidfBaselineRetriever, tokenize  # noqa: E402
from run_experiment import AUDIO_SYNONYM_LEXICON_V1, LexiconExpandedRetriever  # noqa: E402


class ContractValidationError(Exception):
    """Исключение нарушения входного контракта API (HTTP 400)."""

    def __init__(self, error_code: str, message: str):
        super().__init__(message)
        self.error_code = error_code
        self.message = message


class AudioSearchComponent:
    """Минимальный ML-компонент поиска музыкальных ассетов с явным контрактом."""

    def __init__(self, config_path: Path):
        self.config = json.loads(config_path.read_text(encoding="utf-8"))
        self.top_k: int = int(self.config["top_k"])
        self.max_query_chars: int = int(self.config["max_query_chars"])
        self.allowed_splits: set[str] = set(self.config["allowed_splits"])

        # Обучаем IDF строго на train split
        train_docs = [d for d in RAW_CATALOG if d["split"] == "train"]
        self.baseline_engine = TfidfBaselineRetriever()
        self.baseline_engine.fit(train_docs)

        self.lexicon_engine = LexiconExpandedRetriever(AUDIO_SYNONYM_LEXICON_V1)
        self.lexicon_engine.fit(train_docs)

        # Индексируем только разрешённые для выдачи split (исключаем test и неочищенные права)
        self.allowed_catalog = [
            {**doc, "rights_status": "cleared"}
            for doc in RAW_CATALOG
            if doc["split"] in self.allowed_splits
        ]
        self.baseline_engine.index_documents(self.allowed_catalog)
        self.lexicon_engine.index_documents(self.allowed_catalog)

    def validate_payload(self, payload: object) -> tuple[str, bool]:
        """Проверяет структуру JSON-входа и возвращает очищенный запрос и флаг fallback."""
        if not isinstance(payload, dict):
            raise ContractValidationError("object_required", "Request body must be a JSON object")

        if "query" not in payload or not isinstance(payload["query"], str):
            raise ContractValidationError("query_must_be_string", "Field 'query' is required and must be a string")

        cleaned_query = payload["query"].strip()
        if not cleaned_query:
            raise ContractValidationError("empty_query", "Field 'query' must not be empty after trimming whitespace")

        if len(cleaned_query) > self.max_query_chars:
            raise ContractValidationError(
                "query_too_long",
                f"Query length {len(cleaned_query)} exceeds limit of {self.max_query_chars} characters",
            )

        force_fallback = bool(payload.get("force_fallback", False))
        return cleaned_query, force_fallback

    def handle_search(self, payload: object) -> tuple[int, dict]:
        """Единая точка входа: валидация -> модель/словарь -> структурированный ответ."""
        try:
            query_text, force_fallback = self.validate_payload(payload)
        except ContractValidationError as err:
            return 400, {
                "status": "error",
                "error_code": err.error_code,
                "message": err.message,
                "model": self.config["model"],
                "model_version": self.config["model_version"],
                "results": [],
                "human_decision_required": True,
            }

        if not force_fallback:
            normalized_query = self.lexicon_engine.normalize_query_text(query_text)
            raw_hits = self.lexicon_engine.search(query_text, top_k=self.top_k)
            active_tokens = set(tokenize(normalized_query))
            active_model = self.config["model"]
        else:
            normalized_query = " ".join(tokenize(query_text))
            raw_hits = self.baseline_engine.search(query_text, top_k=self.top_k)
            active_tokens = set(tokenize(normalized_query))
            active_model = "tfidf"

        doc_map = {d["track_id"]: d for d in self.allowed_catalog}
        cards = []
        for tid, score in raw_hits:
            doc = doc_map.get(tid)
            if not doc or doc.get("rights_status") != "cleared":
                continue
            matched = sorted(active_tokens.intersection(set(tokenize(doc["description"]))))
            cards.append({
                "track_id": tid,
                "category": doc["category"],
                "mood": doc["mood"],
                "producer": doc["producer"],
                "score": score,
                "matched_tokens": matched,
                "source": f"catalog:{self.config['data_version']}",
                "rights_status": doc["rights_status"],
                "description": doc["description"],
            })

        if not cards:
            status = "fallback" if force_fallback else "no_matches"
        else:
            status = "fallback" if force_fallback else "ok"

        return 200, {
            "status": status,
            "model": active_model,
            "model_version": self.config["model_version"],
            "query": query_text,
            "normalized_query": normalized_query,
            "results": cards,
            "human_decision_required": True,
        }