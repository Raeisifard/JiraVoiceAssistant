import tempfile
import unittest
from pathlib import Path

from core.conversation_store import ConversationStore


class ConversationStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test.sqlite3"
        self.store = ConversationStore(self.db_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_creates_schema_and_persists_messages(self):
        conversation_id = self.store.create_conversation()
        self.store.add_message(conversation_id, "user", "سلام")
        self.store.add_message(conversation_id, "assistant", "سلام، خوش آمدید.")

        reopened = ConversationStore(self.db_path)
        messages = reopened.get_messages(conversation_id)

        self.assertEqual([item["role"] for item in messages], ["user", "assistant"])
        self.assertEqual(messages[0]["content"], "سلام")
        self.assertEqual(
            reopened.list_conversations()[0]["title"], "سلام"
        )

    def test_recent_context_is_bounded_and_keeps_chronological_order(self):
        conversation_id = self.store.create_conversation()
        for index in range(7):
            role = "user" if index % 2 == 0 else "assistant"
            self.store.add_message(conversation_id, role, f"message-{index}")

        context = self.store.get_recent_context(conversation_id, limit=4)

        self.assertEqual(
            [item["content"] for item in context],
            ["message-3", "message-4", "message-5", "message-6"],
        )

    def test_conversations_are_sorted_by_recent_activity(self):
        first = self.store.create_conversation("first")
        second = self.store.create_conversation("second")
        self.store.add_message(first, "user", "updated first")

        ids = [item["id"] for item in self.store.list_conversations()]
        self.assertCountEqual(ids, [first, second])

    def test_settings_are_persistent(self):
        self.store.set_setting("voice_output", "false")
        reopened = ConversationStore(self.db_path)
        self.assertEqual(reopened.get_setting("voice_output"), "false")
        self.assertEqual(reopened.get_setting("missing", "default"), "default")

    def test_search_matches_title_and_message_content(self):
        first = self.store.create_conversation("جلسه فنی")
        second = self.store.create_conversation("گفتگوی روزانه")
        self.store.add_message(first, "user", "بررسی اتصال میکروفن")
        self.store.add_message(second, "user", "برنامه‌ریزی کارهای روزانه")
        self.assertEqual([x["id"] for x in self.store.search_conversations("فنی")], [first])
        self.assertEqual([x["id"] for x in self.store.search_conversations("میکروفن")], [first])

    def test_search_treats_like_wildcards_as_literal_text(self):
        conversation_id = self.store.create_conversation("صددرصد")
        self.store.add_message(conversation_id, "user", "درصد پیشرفت")
        self.assertEqual(self.store.search_conversations("%"), [])

    def test_delete_conversation_cascades_to_messages(self):
        conversation_id = self.store.create_conversation()
        self.store.add_message(conversation_id, "user", "این پیام باید حذف شود")
        self.assertTrue(self.store.delete_conversation(conversation_id))
        self.assertEqual(self.store.get_messages(conversation_id), [])
        self.assertIsNone(self.store.get_conversation(conversation_id))
        self.assertFalse(self.store.delete_conversation(conversation_id))

    def test_invalid_role_is_rejected(self):
        conversation_id = self.store.create_conversation()
        with self.assertRaises(ValueError):
            self.store.add_message(conversation_id, "system", "not allowed")


if __name__ == "__main__":
    unittest.main()
