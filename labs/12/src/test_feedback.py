import sys
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from feedback_server import AudioKnowledgeHitlService  # noqa: E402


class TestKnowledgeAndHitl(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = AudioKnowledgeHitlService(PROJECT_ROOT)

    def test_01_knowledge_layer_traceability(self) -> None:
        code, res = self.svc.search("тягучий подклад хоррор")
        self.assertEqual(code, 200)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["knowledge_layer"]["lexicon_version"], "1.0-montage-slang")
        self.assertEqual(len(res["knowledge_layer"]["applied_rules"]), 2)
        self.assertEqual(res["results"][0]["track_id"], "TRK-016")

    def test_02_rights_filter_blocks_unknown_status(self) -> None:
        # Сначала TRK-016 на 1-м месте
        _, res_before = self.svc.search("мрачный синтезатор бас")
        self.assertEqual(res_before["results"][0]["track_id"], "TRK-016")

        # Помечаем TRK-016 как 'unknown' — правило допуска обязано скрыть его из выдачи
        self.svc.set_track_rights("TRK-016", "unknown")
        _, res_after = self.svc.search("мрачный синтезатор бас")
        returned_ids = [r["track_id"] for r in res_after["results"]]
        self.assertNotIn("TRK-016", returned_ids)

    def test_03_correction_does_not_auto_mutate_catalog(self) -> None:
        code, res = self.svc.handle_feedback({
            "track_id": "TRK-028",
            "action": "correct",
            "actor": "video_editor_demo",
            "proposed_mood": "bright",
            "reason": "Проверка ручного ревью",
        })
        self.assertEqual(code, 200)
        self.assertEqual(res["status"], "pending_review")
        self.assertFalse(res["model_updated"])
        self.assertFalse(res["catalog_mutated"])
        # Исходное настроение в каталоге осталось 'dark'
        doc = next(d for d in self.svc.catalog if d["track_id"] == "TRK-028")
        self.assertEqual(doc["mood"], "dark")

    def test_04_escalation_workflow(self) -> None:
        code, res = self.svc.handle_feedback({
            "track_id": "TRK-019",
            "action": "escalate",
            "actor": "video_editor_demo",
            "reason": "Требуется проверка прав",
        })
        self.assertEqual(code, 200)
        self.assertEqual(res["status"], "pending_review")
        self.assertIsNone(res["proposed_mood"])
        self.assertFalse(res["model_updated"])

    def test_05_invalid_actor_or_action_rejected(self) -> None:
        code_act, _ = self.svc.handle_feedback({
            "track_id": "TRK-016",
            "action": "auto_train",
            "actor": "video_editor_demo",
        })
        self.assertEqual(code_act, 400)

        code_role, _ = self.svc.handle_feedback({
            "track_id": "TRK-016",
            "action": "select",
            "actor": "anonymous_guest",
        })
        self.assertEqual(code_role, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)