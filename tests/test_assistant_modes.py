import tempfile
import unittest
from pathlib import Path

from core.assistant_modes import AssistantModes, handle_slash_command
from core.conversation_store import ConversationStore


class AssistantModesTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.store = ConversationStore(Path(self.temp_dir.name) / "settings.sqlite3")
        self.modes = AssistantModes(self.store)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_all_modes_default_to_enabled(self):
        self.assertEqual(
            self.modes.snapshot(),
            {
                "text_input": True,
                "voice_input": True,
                "text_output": True,
                "voice_output": True,
            },
        )

    def test_modes_are_independent_and_persistent(self):
        self.modes.set("voice_input", False)
        self.modes.set("text_output", False)

        restored = AssistantModes(ConversationStore(self.store.db_path))
        self.assertFalse(restored.get("voice_input"))
        self.assertFalse(restored.get("text_output"))
        self.assertTrue(restored.get("text_input"))
        self.assertTrue(restored.get("voice_output"))

    def test_slash_commands_set_and_toggle_modes(self):
        result = handle_slash_command("/voicein off", self.modes)
        self.assertTrue(result.handled)
        self.assertFalse(self.modes.get("voice_input"))

        handle_slash_command("/voicein", self.modes)
        self.assertTrue(self.modes.get("voice_input"))

    def test_help_status_and_unknown_commands_are_safe(self):
        self.assertIn("/voiceout", handle_slash_command("/help", self.modes).response)
        self.assertIn("ورودی صوت: ON", handle_slash_command("/status", self.modes).response)
        unknown = handle_slash_command("/run powershell", self.modes)
        self.assertTrue(unknown.handled)
        self.assertIn("فرمان شناخته‌شده نیست", unknown.response)
        self.assertTrue(self.modes.get("voice_input"))

    def test_non_command_text_is_not_consumed(self):
        result = handle_slash_command("سلام، حالت چطوره؟", self.modes)
        self.assertFalse(result.handled)


if __name__ == "__main__":
    unittest.main()
