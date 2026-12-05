import tempfile
import unittest
from pathlib import Path

from core.conversation_export import serialize_conversation
from core.conversation_store import ConversationStore


class ConversationExportTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.store = ConversationStore(Path(self.temp_dir.name) / "export.sqlite3")
        self.conversation_id = self.store.create_conversation("آزمایش خروجی")
        self.store.add_message(self.conversation_id, "user", "سلام دنیا")
        self.store.add_message(self.conversation_id, "assistant", "پاسخ دستیار")

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_json_export_preserves_persian_and_metadata(self):
        result = serialize_conversation(self.store, self.conversation_id, "json")
        self.assertIn("آزمایش خروجی", result)
        self.assertIn("سلام دنیا", result)
        self.assertIn('"message_count": 2', result)

    def test_text_export_contains_roles_and_messages(self):
        result = serialize_conversation(self.store, self.conversation_id, "txt")
        self.assertIn("شما", result)
        self.assertIn("دستیار", result)
        self.assertIn("سلام دنیا", result)
        self.assertIn("پاسخ دستیار", result)

    def test_unknown_format_is_rejected(self):
        with self.assertRaises(ValueError):
            serialize_conversation(self.store, self.conversation_id, "xml")

    def test_missing_conversation_is_rejected(self):
        with self.assertRaises(KeyError):
            serialize_conversation(self.store, "missing-id", "json")


if __name__ == "__main__":
    unittest.main()
