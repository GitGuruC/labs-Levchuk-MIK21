import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from search_module import AudioSearchComponent


class SearchRequestHandler(BaseHTTPRequestHandler):
    """Локальный HTTP-обработчик для POST /search и GET /health."""

    component: AudioSearchComponent = None  # type: ignore

    def _send_json(self, http_status: int, body: dict) -> None:
        encoded = json.dumps(body, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(http_status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send_json(200, {
                "status": "healthy",
                "service": self.component.config["service_name"],
                "model": self.component.config["model"],
                "model_version": self.component.config["model_version"],
            })
        else:
            self._send_json(404, {"status": "error", "error_code": "not_found", "message": "Unknown endpoint"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/search":
            self._send_json(404, {"status": "error", "error_code": "not_found", "message": "Unknown endpoint"})
            return

        content_length = int(self.headers.get("Content-Length", 0))
        max_bytes = int(self.component.config["max_body_bytes"])
        if content_length > max_bytes:
            self._send_json(400, {
                "status": "error",
                "error_code": "payload_too_large",
                "message": f"Payload size {content_length} exceeds {max_bytes} bytes",
                "results": [],
                "human_decision_required": True,
            })
            return

        raw_bytes = self.rfile.read(content_length)
        try:
            payload = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, {
                "status": "error",
                "error_code": "invalid_json",
                "message": "Request body must be valid UTF-8 JSON",
                "results": [],
                "human_decision_required": True,
            })
            return

        http_status, response_body = self.component.handle_search(payload)
        self._send_json(http_status, response_body)

    def log_message(self, format: str, *args: object) -> None:
        # Компактный лог запросов в консоль
        print(f"[HTTP] {self.address_string()} - {format % args}")


def generate_api_examples(project_root: Path) -> None:
    """Прогоняет 8 тестовых сценариев через компонент и сохраняет фактические JSON-ответы."""
    config_path = project_root / "config.json"
    results_dir = project_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    component = AudioSearchComponent(config_path)

    test_cases = [
        ("normal", {"query": "мрачный синтезатор бас"}),
        ("synonym", {"query": "тягучий подклад хоррор"}),
        ("partial_synonym", {"query": "драйв танцпол синт"}),
        ("fallback", {"query": "мрачный синтезатор бас", "force_fallback": True}),
        ("unknown_language", {"query": "dark ambient synth"}),
        ("empty", {"query": "   "}),
        ("too_long", {"query": "синтезатор " * 25}),
        ("bad_type", {"query": 42}),
    ]

    recorded = []
    for case_name, inp in test_cases:
        http_code, out = component.handle_search(inp)
        recorded.append({
            "case": case_name,
            "input": inp,
            "http_status": http_code,
            "output": out,
        })
        top_ids = [r["track_id"] for r in out.get("results", [])]
        print(f"Case={case_name:16s} | HTTP={http_code} | status={out['status']:10s} | tracks={top_ids}")

    out_path = results_dir / "api_examples.json"
    out_path.write_text(json.dumps(recorded, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nФактические ответы сохранены в: {out_path}")


def run_server(project_root: Path, host: str, port: int) -> None:
    component = AudioSearchComponent(project_root / "config.json")
    SearchRequestHandler.component = component
    server = ThreadingHTTPServer((host, port), SearchRequestHandler)
    print(f"Audio Search HTTP server started at http://{host}:{port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lab 11 Local Search HTTP Server & Examples Runner")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("examples", help="Run 8 test cases and save factual responses to results/api_examples.json")

    srv_p = subparsers.add_parser("serve", help="Start local HTTP server")
    srv_p.add_argument("--host", type=str, default="127.0.0.1")
    srv_p.add_argument("--port", type=int, default=8765)

    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent

    if args.command == "examples":
        generate_api_examples(root)
    elif args.command == "serve":
        run_server(root, host=args.host, port=args.port)