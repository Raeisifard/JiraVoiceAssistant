"""Independent assistant input/output modes and safe slash-command handling.

Slash commands are an allowlisted control interface. They never invoke a shell,
evaluate Python, or forward command text to the language model.
"""

from dataclasses import dataclass

from core.conversation_store import ConversationStore


MODE_KEYS = {
    "textin": "text_input",
    "voicein": "voice_input",
    "textout": "text_output",
    "voiceout": "voice_output",
}

MODE_LABELS = {
    "text_input": "ورودی متن",
    "voice_input": "ورودی صوت",
    "text_output": "خروجی متن",
    "voice_output": "خروجی صوت",
}

DEFAULT_MODES = {
    "text_input": True,
    "voice_input": True,
    "text_output": True,
    "voice_output": True,
}

HELP_TEXT = (
    "فرمان‌های قابل استفاده:\n"
    "/textin on|off   فعال یا غیرفعال کردن ورودی متنی\n"
    "/voicein on|off  فعال یا غیرفعال کردن ورودی صوتی\n"
    "/textout on|off  فعال یا غیرفعال کردن نمایش پاسخ متنی\n"
    "/voiceout on|off فعال یا غیرفعال کردن پاسخ صوتی\n"
    "/status          نمایش وضعیت حالت‌ها\n"
    "/help            نمایش این راهنما\\n"
    "در صورت حذف on یا off، وضعیت قابلیت تغییر می‌کند."
)


@dataclass(frozen=True)
class CommandResult:
    handled: bool
    response: str = ""
    command: str = ""


class AssistantModes:
    """Persistent, independently configurable input/output modes."""

    def __init__(self, store: ConversationStore):
        self.store = store
        self._values = {}
        for key, default in DEFAULT_MODES.items():
            raw = store.get_setting("mode." + key)
            self._values[key] = default if raw is None else raw.lower() in {
                "1", "true", "yes", "on"
            }

    def get(self, key: str) -> bool:
        if key not in DEFAULT_MODES:
            raise KeyError(key)
        return self._values[key]

    def snapshot(self):
        return dict(self._values)

    def set(self, key: str, enabled: bool):
        if key not in DEFAULT_MODES:
            raise KeyError(key)
        value = bool(enabled)
        self._values[key] = value
        self.store.set_setting("mode." + key, "true" if value else "false")
        return value

    def toggle(self, key: str):
        return self.set(key, not self.get(key))

    def status_text(self):
        lines = ["Current assistant modes:"]
        for key, label in MODE_LABELS.items():
            lines.append(f"{label}: {'ON' if self.get(key) else 'OFF'}")
        return "\n".join(lines)


def _parse_boolean(value):
    normalized = value.strip().lower()
    if normalized in {"on", "true", "1", "yes", "enable", "enabled"}:
        return True
    if normalized in {"off", "false", "0", "no", "disable", "disabled"}:
        return False
    return None


def handle_slash_command(text: str, modes: AssistantModes) -> CommandResult:
    """Handle only known slash commands; never execute arbitrary input."""
    if not isinstance(text, str) or not text.lstrip().startswith("/"):
        return CommandResult(False)

    parts = text.strip().split()
    name = parts[0][1:].lower()
    args = parts[1:]

    if name == "help" and not args:
        return CommandResult(True, HELP_TEXT, name)
    if name == "status" and not args:
        return CommandResult(True, modes.status_text(), name)

    key = MODE_KEYS.get(name)
    if key is None:
        return CommandResult(True, "فرمان شناخته‌شده نیست. برای راهنما /help را وارد کنید.", name)
    if len(args) > 1:
        return CommandResult(True, f"روش استفاده: /{name} on|off", name)

    if not args:
        enabled = modes.toggle(key)
    else:
        enabled = _parse_boolean(args[0])
        if enabled is None:
            return CommandResult(True, f"Usage: /{name} on|off", name)
        modes.set(key, enabled)

    state = "فعال شد" if enabled else "غیرفعال شد"
    return CommandResult(True, f"{MODE_LABELS[key]} {state}.", name)
