import json
import sys
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from search_module import AudioSearchComponent  # noqa: E402
from server import SearchRequestHandler, ThreadingHTTPServer  # noqa: E402


class TestAudioSearchComponent(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.component = AudioSearchComponent(PROJECT_ROOT / "config.json")

    def test_01_normal_literal_query(self) -> None:
        code, res = self.component.handle_search({"query": "мрачный синтезатор бас"})
        self.assertEqual(code, 200)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["model"], "tfidf+lexicon")
        self.assertTrue(res["human_decision_required"])
        self.assertEqual(res["results"][0]["track_id"], "TRK-016")

    def test_02_synonym_expansion_query(self) -> None:
        code, res = self.component.handle_search({"query": "тягучий подклад хоррор"})
        self.assertEqual(code, 200)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["normalized_query"], "тягучий пэд мрачный")
        self.assertEqual(res["results"][0]["track_id"], "TRK-016")

    def test_03_unknown_language_returns_no_matches(self) -> None:
        code, res = self.component.handle_search({"query": "dark ambient synth"})
        self.assertEqual(code, 200)
        self.assertEqual(res["status"], "no_matches")
        self.assertEqual(res["results"], [])

    def test_04_empty_string_returns_400(self) -> None:
        code, res = self.component.handle_search({"query": "   "})
        self.assertEqual(code, 400)
        self.assertEqual(res["error_code"], "empty_query")

    def test_05_too_long_query_returns_400(self) -> None:
        code, res = self.component.handle_search({"query": "а" * 201})
        self.assertEqual(code, 400)
        self.assertEqual(res["error_code"], "query_too_long")

    def test_06_wrong_type_returns_400(self) -> None:
        code, res = self.component.handle_search({"query": 42})
        self.assertEqual(code, 400)
        self.assertEqual(res["error_code"], "query_must_be_string")

    def test_07_list_instead_of_object_returns_400(self) -> None:
        code, res = self.component.handle_search(["мрачный", "бас"])
        self.assertEqual(code, 400)
        self.assertEqual(res["error_code"], "object_required")

    def test_08_fallback_mode(self) -> None:
        code, res = self.component.handle_search({"query": "тягучий подклад хоррор", "force_fallback": True})
        self.assertEqual(code, 200)
        self.assertEqual(res["status"], "fallback")
        self.assertEqual(res["model"], "tfidf")
        self.assertEqual(res["results"], [])

    def test_09_test_split_isolation(self) -> None:
        # Проверяем, что ни одна карточка из test (TRK-031..TRK-045) не возвращается в выдаче
        indexed_ids = {d["track_id"] for d in self.component.allowed_catalog}
        for test_id in [f"TRK-{i:03d}" for i in range(31, 46)]:
            self.assertNotIn(test_id, indexed_ids)

    def test_10_http_endpoint_integration(self) -> None:
        SearchRequestHandler.component = self.component
        srv = ThreadingHTTPServer(("127.0.0.1", 0), SearchRequestHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            req = Request(
                f"http://127.0.0.1:{port}/search",
                data=json.dumps({"query": "чилл кач релакс"}).encode("utf-8"),
                headers={"Content-Type": "application/json; charset=utf-8"},
                method="POST",
            )
            with urlopen(req) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["status"], "ok")
                self.assertEqual(body["results"][0]["track_id"], "TRK-020")

            # Проверка HTTP 400 через реальный сокет
            bad_req = Request(
                f"http://127.0.0.1:{port}/search",
                data=json.dumps({"query": ""}).encode("utf-8"),
                headers={"Content-Type": "application/json; charset=utf-8"},
                method="POST",
            )
            with self.assertRaises(HTTPError) as ctx:
                urlopen(bad_req)
            self.assertEqual(ctx.exception.code, 400)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)