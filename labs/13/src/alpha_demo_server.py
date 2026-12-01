import argparse
import copy
import json
import sys
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# Подключаем базовый модуль из ЛР 7
LABS_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(LABS_DIR / "07" / "src"))

from baseline_search import RAW_CATALOG, TfidfBaselineRetriever, tokenize  # noqa: E402

LEXICON_PATH = LABS_DIR / "12" / "data" / "lexicon_v1.json"


class AlphaDemonstratorEngine:
    """
    Объединённый движок Alpha-версии (ЛР 13):
    - Слой знаний (lexicon_v1.json) с поддержкой контролируемого отказа (simulate_failure)
    - Поиск TF-IDF с замороженным train-IDF и фильтром допуска (rights_status == 'cleared', без test split)
    - Контур обратной связи (/feedback) без автоматического переобучения
    """

    def __init__(self, runtime_dir: Path, simulate_failure: bool = False):
        self.runtime_dir = runtime_dir
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.feedback_file = self.runtime_dir / "alpha_feedback.jsonl"
        self.simulate_failure = simulate_failure

        lexicon_payload = json.loads(LEXICON_PATH.read_text(encoding="utf-8"))
        self.lexicon_version: str = lexicon_payload["lexicon_version"]
        self.synonym_map: dict[str, str] = lexicon_payload["mappings"]

        # Разрешённый каталог Alpha: только train и validation с подтверждёнными правами
        self.catalog: list[dict] = []
        for item in copy.deepcopy(RAW_CATALOG):
            if item["split"] in {"train", "validation"}:
                item["rights_status"] = "cleared"
                self.catalog.append(item)

        train_docs = [d for d in self.catalog if d["split"] == "train"]
        self.retriever = TfidfBaselineRetriever()
        self.retriever.fit(train_docs)
        self.retriever.index_documents(self.catalog)

    def health(self) -> dict:
        return {
            "status": "degraded_fallback" if self.simulate_failure else "healthy",
            "service": "audio-assets-alpha-demonstrator",
            "data_version": "1.0-audio-assets",
            "indexed_tracks": len(self.catalog),
            "lexicon_version": None if self.simulate_failure else self.lexicon_version,
            "simulate_failure": self.simulate_failure,
        }

    def search(self, payload: object) -> tuple[int, dict]:
        t0 = time.perf_counter()
        if not isinstance(payload, dict):
            return 400, {"status": "error", "error_code": "object_required", "results": []}

        raw_query = payload.get("query")
        if not isinstance(raw_query, str):
            return 400, {"status": "error", "error_code": "query_must_be_string", "results": []}

        cleaned_query = raw_query.strip()
        if not cleaned_query:
            return 400, {"status": "error", "error_code": "empty_query", "results": []}

        if len(cleaned_query) > 200:
            return 400, {"status": "error", "error_code": "query_too_long", "results": []}

        force_fallback = bool(payload.get("force_fallback", False)) or self.simulate_failure

        tokens = tokenize(cleaned_query)
        applied_rules = []
        if not force_fallback:
            norm_tokens = []
            for tok in tokens:
                if tok in self.synonym_map:
                    canon = self.synonym_map[tok]
                    norm_tokens.append(canon)
                    applied_rules.append({"from": tok, "to": canon})
                else:
                    norm_tokens.append(tok)
            normalized_query = " ".join(norm_tokens)
            active_model = "tfidf+lexicon"
        else:
            normalized_query = " ".join(tokens)
            active_model = "tfidf"

        hits = self.retriever.search(normalized_query, top_k=3)
        active_set = set(tokenize(normalized_query))

        cards = []
        for tid, score in hits:
            doc = self.retriever.catalog_index.get(tid)
            if not doc or doc.get("rights_status") != "cleared":
                continue
            matched = sorted(active_set.intersection(set(tokenize(doc["description"]))))
            cards.append({
                "track_id": tid,
                "category": doc["category"],
                "mood": doc["mood"],
                "producer": doc["producer"],
                "score": score,
                "matched_tokens": matched,
                "source": "catalog:1.0-audio-assets",
                "rights_status": doc["rights_status"],
                "description": doc["description"],
            })

        if not cards:
            status = "fallback" if force_fallback else "no_matches"
        else:
            status = "fallback" if force_fallback else "ok"

        latency_ms = round((time.perf_counter() - t0) * 1000, 3)
        return 200, {
            "status": status,
            "model": active_model,
            "query": cleaned_query,
            "normalized_query": normalized_query,
            "applied_rules": applied_rules,
            "latency_ms": latency_ms,
            "results": cards,
            "human_decision_required": True,
        }

    def feedback(self, payload: object) -> tuple[int, dict]:
        if not isinstance(payload, dict):
            return 400, {"status": "error", "error_code": "object_required"}

        track_id = payload.get("track_id")
        action = payload.get("action")
        actor = payload.get("actor")
        proposed_mood = payload.get("proposed_mood")

        if not isinstance(track_id, str) or not any(d["track_id"] == track_id for d in self.catalog):
            return 404, {"status": "error", "error_code": "track_not_found"}

        if action not in {"select", "reject", "correct", "escalate"}:
            return 400, {"status": "error", "error_code": "invalid_action"}

        if actor not in {"video_editor_demo", "audio_curator_demo"}:
            return 400, {"status": "error", "error_code": "invalid_actor"}

        review_status = "pending_review" if action in {"correct", "escalate"} else "recorded"
        record = {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "track_id": track_id,
            "action": action,
            "actor": actor,
            "proposed_mood": proposed_mood if action == "correct" else None,
            "status": review_status,
            "model_updated": False,
        }
        with self.feedback_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        return 200, {
            "status": review_status,
            "track_id": track_id,
            "action": action,
            "actor": actor,
            "model_updated": False,
        }


class AlphaDemoHandler(BaseHTTPRequestHandler):
    engine: AlphaDemonstratorEngine = None  # type: ignore

    def _reply(self, code: int, body: dict) -> None:
        raw = json.dumps(body, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._reply(200, self.engine.health())
        else:
            self._reply(404, {"status": "error", "error_code": "not_found"})

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        if length > 4096:
            self._reply(400, {"status": "error", "error_code": "payload_too_large"})
            return
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:
            self._reply(400, {"status": "error", "error_code": "invalid_json"})
            return

        if self.path == "/search":
            code, res = self.engine.search(body)
            self._reply(code, res)
        elif self.path == "/feedback":
            code, res = self.engine.feedback(body)
            self._reply(code, res)
        else:
            self._reply(404, {"status": "error", "error_code": "not_found"})

    def log_message(self, format: str, *args: object) -> None:
        pass


def create_server(host: str, port: int, runtime_dir: Path, simulate_failure: bool = False) -> ThreadingHTTPServer:
    engine = AlphaDemonstratorEngine(runtime_dir=runtime_dir, simulate_failure=simulate_failure)

    class BoundHandler(AlphaDemoHandler):
        pass

    BoundHandler.engine = engine
    return ThreadingHTTPServer((host, port), BoundHandler)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lab 13 Alpha Demonstrator HTTP Server")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--simulate-failure", action="store_true", help="Simulate lexicon failure (fallback mode)")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    srv = create_server(args.host, args.port, root / "runtime", simulate_failure=args.simulate_failure)
    mode = "FALLBACK (simulate-failure)" if args.simulate_failure else "NORMAL (tfidf+lexicon)"
    print(f"Alpha Demonstrator running on http://{args.host}:{args.port} [{mode}] (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.server_close()