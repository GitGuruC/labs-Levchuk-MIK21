import argparse
import copy
import json
import sys
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# Подключаем базовый модуль из ЛР 7
LABS_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(LABS_DIR / "07" / "src"))

from baseline_search import RAW_CATALOG, TfidfBaselineRetriever, tokenize  # noqa: E402

VALID_ACTIONS = {"select", "reject", "correct", "escalate"}
VALID_ACTORS = {"video_editor_demo", "audio_curator_demo"}
VALID_MOODS = {"dark", "calm", "bright"}


class AudioKnowledgeHitlService:
    """
    Сервис поиска музыкальных ассетов с явным слоем знаний (lexicon_v1.json + правила допуска)
    и контуром human-in-the-loop (POST /feedback).
    """

    def __init__(self, project_root: Path):
        self.project_root = project_root
        self.lexicon_path = project_root / "data" / "lexicon_v1.json"
        self.runtime_dir = project_root / "runtime"
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.feedback_log_path = self.runtime_dir / "feedback_events.jsonl"

        lexicon_data = json.loads(self.lexicon_path.read_text(encoding="utf-8"))
        self.lexicon_version: str = lexicon_data["lexicon_version"]
        self.synonym_map: dict[str, str] = lexicon_data["mappings"]

        # Изолированная копия каталога в памяти (исходный RAW_CATALOG не мутируется)
        self.catalog: list[dict] = []
        for item in copy.deepcopy(RAW_CATALOG):
            item["rights_status"] = "cleared"
            self.catalog.append(item)

        # Обучаем IDF строго на train split
        train_docs = [d for d in self.catalog if d["split"] == "train"]
        self.retriever = TfidfBaselineRetriever()
        self.retriever.fit(train_docs)
        self._reindex_allowed()

    def _reindex_allowed(self) -> None:
        """Индексирует только треки из train/validation со статусом rights_status == 'cleared'."""
        allowed_docs = [
            d for d in self.catalog
            if d["split"] in {"train", "validation"} and d.get("rights_status") == "cleared"
        ]
        self.retriever.index_documents(allowed_docs)

    def set_track_rights(self, track_id: str, new_status: str) -> None:
        """Используется в тестах проверки допуска (например, перевод трека в статус 'unknown')."""
        for d in self.catalog:
            if d["track_id"] == track_id:
                d["rights_status"] = new_status
        self._reindex_allowed()

    def normalize_query(self, query_text: str) -> tuple[str, list[dict]]:
        """Возвращает нормализованный запрос и список сработавших правил словаря (объяснимость)."""
        tokens = tokenize(query_text)
        normalized = []
        applied_rules = []
        for tok in tokens:
            if tok in self.synonym_map:
                canonical = self.synonym_map[tok]
                normalized.append(canonical)
                applied_rules.append({"from": tok, "to": canonical, "source": self.lexicon_version})
            else:
                normalized.append(tok)
        return " ".join(normalized), applied_rules

    def search(self, query_text: str, top_k: int = 3) -> tuple[int, dict]:
        if not isinstance(query_text, str) or not query_text.strip():
            return 400, {"status": "error", "error_code": "empty_query", "results": []}

        norm_query, applied_rules = self.normalize_query(query_text)
        hits = self.retriever.search(norm_query, top_k=top_k)
        norm_tokens = set(tokenize(norm_query))

        results = []
        for tid, score in hits:
            doc = self.retriever.catalog_index.get(tid)
            if not doc or doc.get("rights_status") != "cleared":
                continue
            matched = sorted(norm_tokens.intersection(set(tokenize(doc["description"]))))
            results.append({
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

        status = "ok" if results else "no_matches"
        return 200, {
            "status": status,
            "query": query_text.strip(),
            "normalized_query": norm_query,
            "knowledge_layer": {
                "lexicon_version": self.lexicon_version,
                "applied_rules": applied_rules,
                "rights_filter": "rights_status == 'cleared' AND split in {'train', 'validation'}",
            },
            "results": results,
            "human_decision_required": True,
        }

    def handle_feedback(self, payload: object) -> tuple[int, dict]:
        """Обрабатывает решение человека: select, reject, correct, escalate."""
        if not isinstance(payload, dict):
            return 400, {"status": "error", "error_code": "object_required"}

        track_id = payload.get("track_id")
        action = payload.get("action")
        actor = payload.get("actor")
        proposed_mood = payload.get("proposed_mood")
        reason = str(payload.get("reason", "")).strip()

        if not isinstance(track_id, str) or not track_id.strip():
            return 400, {"status": "error", "error_code": "track_id_required"}

        target_doc = next((d for d in self.catalog if d["track_id"] == track_id), None)
        if not target_doc:
            return 404, {"status": "error", "error_code": "track_not_found", "track_id": track_id}

        if action not in VALID_ACTIONS:
            return 400, {
                "status": "error",
                "error_code": "invalid_action",
                "allowed_actions": sorted(VALID_ACTIONS),
            }

        if actor not in VALID_ACTORS:
            return 400, {
                "status": "error",
                "error_code": "invalid_actor",
                "allowed_actors": sorted(VALID_ACTORS),
            }

        if action == "correct":
            if not isinstance(proposed_mood, str) or not proposed_mood.strip():
                return 400, {"status": "error", "error_code": "proposed_mood_required_for_correct"}
            proposed_mood = proposed_mood.strip()
        else:
            proposed_mood = None

        review_status = "pending_review" if action in {"correct", "escalate"} else "recorded"
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        event_record = {
            "timestamp": timestamp,
            "track_id": track_id,
            "action": action,
            "actor": actor,
            "current_category": target_doc["category"],
            "current_mood": target_doc["mood"],
            "proposed_mood": proposed_mood,
            "reason": reason,
            "status": review_status,
            "model_updated": False,
            "catalog_mutated": False,
        }

        with self.feedback_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event_record, ensure_ascii=False) + "\n")

        return 200, {
            "status": review_status,
            "track_id": track_id,
            "action": action,
            "actor": actor,
            "current_mood": target_doc["mood"],
            "proposed_mood": proposed_mood,
            "model_updated": False,
            "catalog_mutated": False,
            "message": (
                "Событие передано куратору каталога на ручную проверку; исходный каталог и модель не изменены."
                if review_status == "pending_review"
                else "Решение пользователя зафиксировано в журнале."
            ),
        }


class HitlHttpHandler(BaseHTTPRequestHandler):
    service: AudioKnowledgeHitlService = None  # type: ignore

    def _send_json(self, code: int, data: dict) -> None:
        raw = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:
            self._send_json(400, {"status": "error", "error_code": "invalid_json"})
            return

        if self.path == "/search":
            code, res = self.service.search(body.get("query", "") if isinstance(body, dict) else "")
            self._send_json(code, res)
        elif self.path == "/feedback":
            code, res = self.service.handle_feedback(body)
            self._send_json(code, res)
        else:
            self._send_json(404, {"status": "error", "error_code": "not_found"})

    def log_message(self, format: str, *args: object) -> None:
        print(f"[HTTP] {self.address_string()} - {format % args}")


def generate_feedback_svg(output_path: Path) -> None:
    """Генерирует схему потока знаний и human-in-the-loop (SVG)."""
    svg = """<svg xmlns="http://www.w3.org/2000/svg" width="980" height="360" viewBox="0 0 980 360">
  <style>
    .box { fill: #f4f7fb; stroke: #2c4d75; stroke-width: 2; rx: 8; }
    .know { fill: #eef6ff; stroke: #1565c0; stroke-width: 2; rx: 8; }
    .hitl { fill: #fff8e7; stroke: #b87a00; stroke-width: 2; rx: 8; }
    .safe { fill: #eef7ee; stroke: #2e7d32; stroke-width: 2; rx: 8; }
    .title { font: bold 17px sans-serif; fill: #1a2b42; }
    .label { font: bold 12px sans-serif; fill: #1a2b42; text-anchor: middle; }
    .sub { font: 11px sans-serif; fill: #4a5568; text-anchor: middle; }
    .arrow { stroke: #2c4d75; stroke-width: 2; fill: none; marker-end: url(#m); }
    .dash { stroke: #b87a00; stroke-width: 2; stroke-dasharray: 5,3; fill: none; marker-end: url(#m); }
  </style>
  <defs>
    <marker id="m" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto">
      <path d="M0,0 L0,6 L9,3 z" fill="#2c4d75" />
    </marker>
  </defs>
  <text x="20" y="32" class="title">Поток знаний и Human-in-the-Loop (ЛР 12: Поиск аудио-ассетов)</text>

  <!-- Верхний ряд: Поиск -->
  <rect x="20" y="60" width="140" height="62" class="box"/>
  <text x="90" y="87" class="label">1. Запрос query</text>
  <text x="90" y="105" class="sub">POST /search</text>

  <rect x="195" y="60" width="165" height="62" class="know"/>
  <text x="277" y="87" class="label">2. Слой знаний</text>
  <text x="277" y="105" class="sub">lexicon_v1.json</text>

  <rect x="395" y="60" width="165" height="62" class="box"/>
  <text x="477" y="87" class="label">3. TF-IDF Модель</text>
  <text x="477" y="105" class="sub">замороженный train-IDF</text>

  <rect x="595" y="60" width="170" height="62" class="know"/>
  <text x="680" y="87" class="label">4. Фильтр допуска</text>
  <text x="680" y="105" class="sub">rights_status == cleared</text>

  <rect x="800" y="60" width="160" height="62" class="box"/>
  <text x="880" y="87" class="label">5. Top-3 + Source</text>
  <text x="880" y="105" class="sub">matched_tokens, status</text>

  <!-- Нижний ряд: Human-in-the-loop -->
  <rect x="800" y="210" width="160" height="68" class="hitl"/>
  <text x="880" y="237" class="label">6. Видеомонтажёр</text>
  <text x="880" y="255" class="sub">select / reject /</text>
  <text x="880" y="270" class="sub">correct / escalate</text>

  <rect x="555" y="210" width="200" height="68" class="hitl"/>
  <text x="655" y="237" class="label">7. POST /feedback</text>
  <text x="655" y="255" class="sub">status=pending_review</text>
  <text x="655" y="270" class="sub">model_updated=false</text>

  <rect x="305" y="210" width="205" height="68" class="safe"/>
  <text x="407" y="237" class="label">8. Журнал событий</text>
  <text x="407" y="255" class="sub">runtime/feedback_events.jsonl</text>
  <text x="407" y="270" class="sub">каталог clean не изменён</text>

  <rect x="45" y="210" width="215" height="68" class="safe"/>
  <text x="152" y="237" class="label">9. Аудит куратором</text>
  <text x="152" y="255" class="sub">audio_curator_demo</text>
  <text x="152" y="270" class="sub">новая версия v1.1 при приёме</text>

  <!-- Стрелки -->
  <line x1="160" y1="91" x2="195" y2="91" class="arrow"/>
  <line x1="360" y1="91" x2="395" y2="91" class="arrow"/>
  <line x1="560" y1="91" x2="595" y2="91" class="arrow"/>
  <line x1="765" y1="91" x2="800" y2="91" class="arrow"/>
  <line x1="880" y1="122" x2="880" y2="210" class="arrow"/>
  <line x1="800" y1="244" x2="755" y2="244" class="arrow"/>
  <line x1="555" y1="244" x2="510" y2="244" class="arrow"/>
  <line x1="305" y1="244" x2="260" y2="244" class="arrow"/>
  <path d="M152,210 L152,160 L277,160 L277,122" class="dash"/>
</svg>"""
    output_path.write_text(svg, encoding="utf-8")


def generate_examples(project_root: Path) -> None:
    """Генерирует SVG-схему и сохраняет реальные примеры исправления и эскалации."""
    results_dir = project_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    svc = AudioKnowledgeHitlService(project_root)

    # Очищаем прошлый runtime-лог перед генерацией эталонных примеров
    if svc.feedback_log_path.exists():
        svc.feedback_log_path.unlink()

    generate_feedback_svg(svc.runtime_dir / "feedback_flow.svg")

    # Пример 1: Предложение исправить настроение (correct)
    req_correct = {
        "track_id": "TRK-028",
        "action": "correct",
        "actor": "video_editor_demo",
        "proposed_mood": "bright",
        "reason": "Трек выдан по запросу про кантри, но звучит минорно (dark), а не весело",
    }
    code_1, res_1 = svc.handle_feedback(req_correct)

    # Пример 2: Эскалация спорных авторских прав на проверку куратору (escalate)
    req_escalate = {
        "track_id": "TRK-019",
        "action": "escalate",
        "actor": "video_editor_demo",
        "reason": "В описании указан виниловый семпл — требуется проверка очистки прав на семпл",
    }
    code_2, res_2 = svc.handle_feedback(req_escalate)

    # Пример 3: Подтверждение выбора трека (select)
    req_select = {
        "track_id": "TRK-016",
        "action": "select",
        "actor": "video_editor_demo",
        "reason": "Трек выбран для монтажа сцены",
    }
    code_3, res_3 = svc.handle_feedback(req_select)

    examples = [
        {"case": "correction_proposed", "input": req_correct, "http_status": code_1, "output": res_1},
        {"case": "rights_escalation", "input": req_escalate, "http_status": code_2, "output": res_2},
        {"case": "track_selected", "input": req_select, "http_status": code_3, "output": res_3},
    ]

    out_file = results_dir / "feedback_examples.json"
    out_file.write_text(json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf-8")

    for ex in examples:
        print(f"Case={ex['case']:20s} | HTTP={ex['http_status']} | status={ex['output']['status']:14s} | model_updated={ex['output']['model_updated']}")
    print(f"\nПримеры сохранены в: {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lab 12 Knowledge Integration & HITL Service")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("examples", help="Generate SVG diagram and factual feedback examples")

    srv_p = subparsers.add_parser("serve", help="Run local HTTP server with /search and /feedback")
    srv_p.add_argument("--host", type=str, default="127.0.0.1")
    srv_p.add_argument("--port", type=int, default=8766)

    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent

    if args.command == "examples":
        generate_examples(root)
    elif args.command == "serve":
        HitlHttpHandler.service = AudioKnowledgeHitlService(root)
        server = ThreadingHTTPServer((args.host, args.port), HitlHttpHandler)
        print(f"HITL Server running at http://{args.host}:{args.port} (Ctrl+C to stop)")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            server.server_close()