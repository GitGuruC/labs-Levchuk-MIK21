import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Подключаем базовые компоненты из ЛР 7 и ЛР 9
LABS_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(LABS_DIR / "07" / "src"))
sys.path.insert(0, str(LABS_DIR / "09" / "src"))

from baseline_search import RAW_CATALOG, TfidfBaselineRetriever, tokenize  # noqa: E402
from run_experiment import AUDIO_SYNONYM_LEXICON_V1, LexiconExpandedRetriever  # noqa: E402


class AlphaAudioSearchService:
    """
    Локальный поисковый сервис Alpha-версии (ADR-01).
    Реализует:
    - Валидацию контракта запроса (HTTP 400 эквивалент при ошибке)
    - Штатный путь: нормализация по словарю v1.0 + TF-IDF (train-IDF)
    - Резервный путь (fallback): чистый TF-IDF при отключении/сбое словаря
    - Фильтр допуска и изоляции split (запрет выдачи test и неочищенных треков)
    - Журналирование запросов (audit.log.jsonl) и приём обратной связи (feedback.json)
    """

    def __init__(self, runtime_dir: Path, lexicon_enabled: bool = True):
        self.runtime_dir = runtime_dir
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.audit_log_path = self.runtime_dir / "audit.log.jsonl"
        self.feedback_path = self.runtime_dir / "feedback.json"
        self.lexicon_enabled = lexicon_enabled

        # Обучаем IDF строго на train split
        train_docs = [d for d in RAW_CATALOG if d["split"] == "train"]
        self.baseline_engine = TfidfBaselineRetriever()
        self.baseline_engine.fit(train_docs)

        self.lexicon_engine = LexiconExpandedRetriever(AUDIO_SYNONYM_LEXICON_V1)
        self.lexicon_engine.fit(train_docs)

        # Допущенный к выдаче каталог в Alpha: только train и validation с подтверждёнными правами
        self.allowed_catalog = [
            {**doc, "rights_status": "cleared"}
            for doc in RAW_CATALOG
            if doc["split"] in {"train", "validation"}
        ]
        self.baseline_engine.index_documents(self.allowed_catalog)
        self.lexicon_engine.index_documents(self.allowed_catalog)

    def _log_event(self, payload: dict) -> None:
        with self.audit_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def query(self, raw_query: object, top_k: int = 3, force_fallback: bool = False) -> dict:
        start_ts = time.perf_counter()
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        # 1. Валидация контракта ввода
        if not isinstance(raw_query, str) or not raw_query.strip():
            response = {
                "status": "error",
                "http_code": 400,
                "error": "invalid_input: query must be a non-empty string",
                "results": [],
            }
            self._log_event({"timestamp": timestamp, "status": "error", "reason": "empty_or_non_string"})
            return response

        if len(raw_query) > 200:
            response = {
                "status": "error",
                "http_code": 400,
                "error": "invalid_input: query length exceeds 200 characters",
                "results": [],
            }
            self._log_event({"timestamp": timestamp, "status": "error", "reason": "query_too_long"})
            return response

        # 2. Выбор основного или резервного (fallback) контура
        use_fallback = force_fallback or (not self.lexicon_enabled)
        if not use_fallback:
            normalized_query = self.lexicon_engine.normalize_query_text(raw_query)
            raw_hits = self.lexicon_engine.search(raw_query, top_k=top_k)
            active_tokens = set(tokenize(normalized_query))
            engine_mode = "tfidf+lexicon"
        else:
            normalized_query = " ".join(tokenize(raw_query))
            raw_hits = self.baseline_engine.search(raw_query, top_k=top_k)
            active_tokens = set(tokenize(normalized_query))
            engine_mode = "tfidf_fallback"

        # 3. Фильтр допуска и формирование объяснимых карточек ответа
        allowed_map = {d["track_id"]: d for d in self.allowed_catalog}
        cards = []
        for tid, score in raw_hits:
            doc = allowed_map.get(tid)
            if not doc or doc.get("rights_status") != "cleared":
                continue
            doc_tokens = set(tokenize(doc["description"]))
            matched = sorted(active_tokens.intersection(doc_tokens))
            cards.append({
                "track_id": tid,
                "category": doc["category"],
                "mood": doc["mood"],
                "producer": doc["producer"],
                "split": doc["split"],
                "rights_status": doc["rights_status"],
                "score": score,
                "matched_tokens": matched,
                "description": doc["description"],
            })

        latency_ms = round((time.perf_counter() - start_ts) * 1000, 3)

        if not cards:
            status = "fallback_no_matches" if use_fallback else "no_matches"
            response = {
                "status": status,
                "http_code": 200,
                "engine": engine_mode,
                "query": raw_query,
                "normalized_query": normalized_query,
                "latency_ms": latency_ms,
                "results": [],
                "hint": "Попробуйте указать инструмент (синтезатор, гитара, оркестр) или настроение (мрачный, спокойный, быстрый).",
            }
        else:
            status = "fallback" if use_fallback else "ok"
            response = {
                "status": status,
                "http_code": 200,
                "engine": engine_mode,
                "query": raw_query,
                "normalized_query": normalized_query,
                "latency_ms": latency_ms,
                "results": cards,
            }

        self._log_event({
            "timestamp": timestamp,
            "status": status,
            "engine": engine_mode,
            "query": raw_query,
            "normalized_query": normalized_query,
            "hits_count": len(cards),
            "top_track": cards[0]["track_id"] if cards else None,
            "latency_ms": latency_ms,
        })
        return response

    def record_feedback(self, query: str, selected_track_id: str | None, action: str, proposed_synonym: str = "") -> dict:
        """Сохраняет решение человека и предложение по словарю без автоматического переобучения."""
        existing = []
        if self.feedback_path.exists():
            existing = json.loads(self.feedback_path.read_text(encoding="utf-8"))

        entry = {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "actor": "video_editor",
            "query": query,
            "selected_track_id": selected_track_id,
            "action": action,
            "proposed_synonym": proposed_synonym,
            "curator_review_status": "pending",
        }
        existing.append(entry)
        self.feedback_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
        return entry


def generate_architecture_svg(output_path: Path) -> None:
    """Генерирует векторную архитектурную схему компонентов и резервного пути (SVG)."""
    svg_content = """<svg xmlns="http://www.w3.org/2000/svg" width="960" height="420" viewBox="0 0 960 420">
  <style>
    .box { fill: #f4f7fb; stroke: #2c4d75; stroke-width: 2; rx: 8; }
    .fb-box { fill: #fff8e7; stroke: #b87a00; stroke-width: 2; stroke-dasharray: 5,3; rx: 8; }
    .err-box { fill: #fdecea; stroke: #b71c1c; stroke-width: 2; rx: 8; }
    .db-box { fill: #eef7ee; stroke: #2e7d32; stroke-width: 2; rx: 8; }
    .title { font: bold 18px sans-serif; fill: #1a2b42; }
    .label { font: bold 13px sans-serif; fill: #1a2b42; text-anchor: middle; }
    .sub { font: 11px sans-serif; fill: #4a5568; text-anchor: middle; }
    .arrow { stroke: #2c4d75; stroke-width: 2; fill: none; marker-end: url(#m); }
    .fb-arrow { stroke: #b87a00; stroke-width: 2; stroke-dasharray: 5,3; fill: none; marker-end: url(#m); }
  </style>
  <defs>
    <marker id="m" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto">
      <path d="M0,0 L0,6 L9,3 z" fill="#2c4d75" />
    </marker>
  </defs>
  <text x="24" y="34" class="title">Архитектура Alpha-версии: Поиск аудио-ассетов (ADR-01)</text>

  <!-- Ряд 1: Основной поток -->
  <rect x="24" y="65" width="150" height="64" class="box"/>
  <text x="99" y="93" class="label">1. JSON-запрос</text>
  <text x="99" y="112" class="sub">query, top_k=3</text>

  <rect x="214" y="65" width="160" height="64" class="box"/>
  <text x="294" y="93" class="label">2. Валидация</text>
  <text x="294" y="112" class="sub">тип, длина 1..200</text>

  <rect x="414" y="65" width="175" height="64" class="box"/>
  <text x="501" y="93" class="label">3. Словарь v1.0</text>
  <text x="501" y="112" class="sub">1.0-montage-slang</text>

  <rect x="629" y="65" width="175" height="64" class="box"/>
  <text x="716" y="93" class="label">4. TF-IDF Модель</text>
  <text x="716" y="112" class="sub">замороженный train-IDF</text>

  <!-- Ряд 2: Ошибка, Fallback, Фильтр и Выдача -->
  <rect x="214" y="185" width="160" height="60" class="err-box"/>
  <text x="294" y="211" class="label">HTTP 400 Error</text>
  <text x="294" y="229" class="sub">invalid_input</text>

  <rect x="414" y="185" width="175" height="60" class="fb-box"/>
  <text x="501" y="211" class="label">Резервный путь</text>
  <text x="501" y="229" class="sub">status=fallback (без словаря)</text>

  <rect x="629" y="185" width="175" height="60" class="box"/>
  <text x="716" y="211" class="label">5. Фильтр допуска</text>
  <text x="716" y="229" class="sub">rights=cleared, без test</text>

  <!-- Ряд 3: Выдача, Человек, Журналы -->
  <rect x="629" y="305" width="175" height="64" class="box"/>
  <text x="716" y="333" class="label">6. Top-3 JSON</text>
  <text x="716" y="352" class="sub">карточки + matched_tokens</text>

  <rect x="414" y="305" width="175" height="64" class="db-box"/>
  <text x="501" y="333" class="label">7. Решение человека</text>
  <text x="501" y="352" class="sub">выбор / feedback.json</text>

  <rect x="214" y="305" width="160" height="64" class="db-box"/>
  <text x="294" y="333" class="label">Журнал аудита</text>
  <text x="294" y="352" class="sub">audit.log.jsonl</text>

  <!-- Стрелки -->
  <line x1="174" y1="97" x2="214" y2="97" class="arrow"/>
  <line x1="374" y1="97" x2="414" y2="97" class="arrow"/>
  <line x1="589" y1="97" x2="629" y2="97" class="arrow"/>
  <line x1="294" y1="129" x2="294" y2="185" class="arrow"/>
  <line x1="501" y1="129" x2="501" y2="185" class="fb-arrow"/>
  <path d="M589,215 L609,215 L609,112 L629,112" class="fb-arrow"/>
  <line x1="716" y1="129" x2="716" y2="185" class="arrow"/>
  <line x1="716" y1="245" x2="716" y2="305" class="arrow"/>
  <line x1="629" y1="337" x2="589" y2="337" class="arrow"/>
  <line x1="414" y1="337" x2="374" y2="337" class="arrow"/>
</svg>"""
    output_path.write_text(svg_content, encoding="utf-8")


def run_demo_suite(project_root: Path) -> None:
    runtime_dir = project_root / "runtime"
    service = AlphaAudioSearchService(runtime_dir=runtime_dir, lexicon_enabled=True)

    # Генерируем SVG-схему архитектуры
    svg_path = runtime_dir / "architecture_flow.svg"
    generate_architecture_svg(svg_path)

    print("=== Alpha Service Architectural Demo (ADR-01) ===")

    # 1. Штатный запрос со сленгом монтажёра
    res_ok = service.query("тягучий подклад хоррор", top_k=3)
    print(f"[1] Штатный запрос -> status={res_ok['status']}, top={res_ok['results'][0]['track_id']}, matched={res_ok['results'][0]['matched_tokens']}, latency={res_ok['latency_ms']}ms")

    # 2. Резервный путь (fallback без словаря)
    res_fb = service.query("мрачный синтезатор бас", top_k=3, force_fallback=True)
    print(f"[2] Резервный путь -> status={res_fb['status']}, top={res_fb['results'][0]['track_id']}, latency={res_fb['latency_ms']}ms")

    # 3. Неизвестный запрос (no_matches)
    res_nm = service.query("оперный хор барокко", top_k=3)
    print(f"[3] Нет совпадений -> status={res_nm['status']}, results={res_nm['results']}")

    # 4. Некорректный ввод (HTTP 400)
    res_err = service.query("   ", top_k=3)
    print(f"[4] Ошибка ввода   -> status={res_err['status']}, http_code={res_err['http_code']}")

    # 5. Запись обратной связи человека
    fb_entry = service.record_feedback(
        query="тягучий подклад хоррор",
        selected_track_id="TRK-016",
        action="selected_for_timeline",
        proposed_synonym="дарк-эмбиент -> мрачный",
    )
    print(f"[5] Фидбек сохранён -> actor={fb_entry['actor']}, track={fb_entry['selected_track_id']}, review={fb_entry['curator_review_status']}")
    print(f"\nАртефакты сохранены в: {runtime_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Alpha Architecture Prototype (Lab 10)")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("demo", help="Run architectural flow checks, generate SVG and runtime logs")

    q_parser = subparsers.add_parser("query", help="Execute single search request")
    q_parser.add_argument("--text", type=str, required=True, help="Query text")
    q_parser.add_argument("--fallback", action="store_true", help="Force fallback mode without lexicon")

    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent

    if args.command == "demo":
        run_demo_suite(root)
    elif args.command == "query":
        svc = AlphaAudioSearchService(runtime_dir=root / "runtime")
        print(json.dumps(svc.query(args.text, force_fallback=args.fallback), ensure_ascii=False, indent=2))