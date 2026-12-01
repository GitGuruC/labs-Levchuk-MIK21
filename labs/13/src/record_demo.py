import json
import threading
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from alpha_demo_server import create_server


def http_call(method: str, url: str, payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json; charset=utf-8"} if data is not None else {}
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(req) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def record_walkthrough(project_root: Path) -> None:
    results_dir = project_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    runtime_dir = project_root / "runtime"

    # Очищаем прошлый лог демонстрации
    fb_log = runtime_dir / "alpha_feedback.jsonl"
    if fb_log.exists():
        fb_log.unlink()

    # Поднимаем основной сервер Alpha (порт 0 — свободный системный порт)
    srv_main = create_server("127.0.0.1", 0, runtime_dir, simulate_failure=False)
    port_main = srv_main.server_address[1]
    t_main = threading.Thread(target=srv_main.serve_forever, daemon=True)
    t_main.start()

    # Поднимаем резервный сервер с контролируемым отказом словаря (--simulate-failure)
    srv_fail = create_server("127.0.0.1", 0, runtime_dir, simulate_failure=True)
    port_fail = srv_fail.server_address[1]
    t_fail = threading.Thread(target=srv_fail.serve_forever, daemon=True)
    t_fail.start()

    steps_plan = [
        ("1. Проверка состояния сервиса", "GET", f"http://127.0.0.1:{port_main}/health", None),
        ("2. Штатный запрос со сленгом монтажёра", "POST", f"http://127.0.0.1:{port_main}/search", {"query": "тягучий подклад хоррор"}),
        ("3. Выбор трека пользователем (HITL)", "POST", f"http://127.0.0.1:{port_main}/feedback", {"track_id": "TRK-016", "action": "select", "actor": "video_editor_demo"}),
        ("4. Ошибка ввода: пустая строка (HTTP 400)", "POST", f"http://127.0.0.1:{port_main}/search", {"query": "   "}),
        ("5. Неизвестный язык запроса (no_matches)", "POST", f"http://127.0.0.1:{port_main}/search", {"query": "dark ambient synth"}),
        ("6. Контролируемый отказ словаря (fallback)", "POST", f"http://127.0.0.1:{port_fail}/search", {"query": "мрачный синтезатор бас"}),
        ("7. Потеря сленгового запроса в fallback", "POST", f"http://127.0.0.1:{port_fail}/search", {"query": "тягучий подклад хоррор"}),
    ]

    recorded_steps = []
    txt_lines = ["=== ПРОТОКОЛ END-TO-END ДЕМОНСТРАЦИИ ALPHA (ЛР 13) ===", ""]
    cast_events = []
    t_start = time.perf_counter()

    def push_cast(line: str) -> None:
        elapsed = round(time.perf_counter() - t_start, 4)
        cast_events.append([elapsed, "o", line + "\r\n"])

    push_cast("$ python src/record_demo.py")

    try:
        for title, method, url, body in steps_plan:
            code, resp = http_call(method, url, body)
            short_path = "/" + url.split("/", 3)[-1]
            track_ids = [r["track_id"] for r in resp.get("results", [])]
            summary_str = (
                f"status={resp.get('status')}, tracks={track_ids}"
                if "results" in resp
                else f"status={resp.get('status')}, model_updated={resp.get('model_updated')}"
            )

            recorded_steps.append({
                "step": title,
                "method": method,
                "path": short_path,
                "request": body,
                "http_status": code,
                "response": resp,
            })

            log_block = (
                f"[{title}]\n"
                f"  -> {method} {short_path} | body={json.dumps(body, ensure_ascii=False)}\n"
                f"  <- HTTP {code} | {summary_str}\n"
            )
            txt_lines.append(log_block)
            push_cast(log_block.replace("\n", "\r\n"))
            print(log_block.strip())
            time.sleep(0.05)
    finally:
        srv_main.shutdown()
        srv_main.server_close()
        srv_fail.shutdown()
        srv_fail.server_close()

    # 1. Сохраняем walkthrough.json
    (results_dir / "walkthrough.json").write_text(
        json.dumps(recorded_steps, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 2. Сохраняем walkthrough.txt
    (results_dir / "walkthrough.txt").write_text("\n".join(txt_lines), encoding="utf-8")

    # 3. Сохраняем walkthrough.cast (формат asciicast v2)
    header = {
        "version": 2,
        "width": 100,
        "height": 30,
        "timestamp": int(time.time()),
        "title": "Alpha Demonstrator Walkthrough (Lab 13)",
    }
    cast_lines = [json.dumps(header, ensure_ascii=False)] + [
        json.dumps(ev, ensure_ascii=False) for ev in cast_events
    ]
    (results_dir / "walkthrough.cast").write_text("\n".join(cast_lines) + "\n", encoding="utf-8")
    print(f"\nЗапись демонстрации завершена. Файлы сохранены в: {results_dir}")


if __name__ == "__main__":
    record_walkthrough(Path(__file__).resolve().parent.parent)