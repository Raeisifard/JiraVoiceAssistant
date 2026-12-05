import html
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont
from PySide6.QtMultimedia import QMediaDevices
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QPushButton, QFrame, QListWidget, QListWidgetItem,
    QTextBrowser, QProgressBar, QLineEdit, QCheckBox
)

from ui.audio_settings import AudioSettingsDialog
from core.voice_controller import VoiceSession
from core.audio_devices import get_audio_device_status, refresh_portaudio_devices
from core.conversation_store import ConversationStore
from core.assistant_modes import AssistantModes, handle_slash_command


class StatusCard(QFrame):
    def __init__(self, title, status="آماده", color="#35C98A"):
        super().__init__()
        self.setObjectName("statusCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(7)
        self.title_label = QLabel(title)
        self.title_label.setObjectName("mutedText")
        self.status_label = QLabel(status)
        self.status_label.setObjectName("statusValue")
        self.set_status(status, color)
        layout.addWidget(self.title_label)
        layout.addWidget(self.status_label)

    def set_status(self, status, color="#35C98A"):
        self.status_label.setText(status)
        self.status_label.setStyleSheet(f"color: {color}; font-weight: 600;")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("دستیار صوتی فارسی")
        self.resize(1440, 900)
        self.setMinimumSize(1100, 700)
        self.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self.session = None
        self.is_conversation_active = False
        self.store = ConversationStore()
        self.modes = AssistantModes(self.store)
        self.current_conversation_id = None
        self._build_ui()
        self._load_theme()
        self._audio_input_available = False
        self._audio_output_available = False
        # Qt Multimedia receives native Windows endpoint hot-plug notifications.
        # PortAudio is refreshed only after a notification and while no stream is open.
        self.media_devices = QMediaDevices(self)
        self.media_devices.audioInputsChanged.connect(self._on_audio_devices_changed)
        self.media_devices.audioOutputsChanged.connect(self._on_audio_devices_changed)

        # A low-frequency fallback refreshes the UI but is not relied on for hot-plug.
        self.audio_status_timer = QTimer(self)
        self.audio_status_timer.setInterval(10000)
        self.audio_status_timer.timeout.connect(self._refresh_audio_status)
        self.audio_status_timer.start()
        self._refresh_audio_status()
        self._refresh_history_list()

    def _build_ui(self):
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        main_layout = QVBoxLayout(root)
        main_layout.setContentsMargins(24, 20, 24, 18)
        main_layout.setSpacing(18)
        main_layout.addWidget(self._build_header())
        main_layout.addWidget(self._build_status_row())
        content = QHBoxLayout()
        content.setSpacing(18)
        content.addWidget(self._build_conversation_panel(), 3)
        content.addWidget(self._build_history_panel(), 1)
        main_layout.addLayout(content, 1)
        main_layout.addWidget(self._build_footer())

    def _build_header(self):
        header = QFrame()
        header.setObjectName("header")
        layout = QHBoxLayout(header)
        layout.setContentsMargins(20, 14, 20, 14)
        brand = QVBoxLayout()
        title = QLabel("دستیار صوتی هوشمند")
        title.setObjectName("pageTitle")
        subtitle = QLabel("گفت‌وگوی آفلاین فارسی")
        subtitle.setObjectName("mutedText")
        brand.addWidget(title)
        brand.addWidget(subtitle)
        self.ready_badge = QLabel("●  آماده به کار")
        self.ready_badge.setObjectName("readyBadge")
        self.headset_badge = QLabel("🎧 هدست: در حال بررسی")
        self.headset_badge.setObjectName("deviceBadge")
        self.mic_badge = QLabel("🎤 میکروفون: بررسی")
        self.mic_badge.setObjectName("deviceBadge")
        self.output_badge = QLabel("🔊 خروجی: بررسی")
        self.output_badge.setObjectName("deviceBadge")
        self.settings_button = QPushButton("⚙  تنظیمات صوتی")
        self.settings_button.setObjectName("settingsButton")
        self.settings_button.clicked.connect(self._open_audio_settings)
        layout.addLayout(brand)
        layout.addStretch()
        layout.addWidget(self.headset_badge)
        layout.addWidget(self.mic_badge)
        layout.addWidget(self.output_badge)
        layout.addWidget(self.settings_button)
        layout.addWidget(self.ready_badge)
        return header

    def _build_status_row(self):
        container = QWidget()
        layout = QGridLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        self.asr_card = StatusCard("تشخیص گفتار (ASR)", "متوقف", "#91A0B5")
        self.llm_card = StatusCard("مدل هوشمند (LLM)", "متوقف", "#91A0B5")
        self.tts_card = StatusCard("تولید صدا (TTS)", "متوقف", "#91A0B5")
        self.audio_card = StatusCard("ورودی و خروجی صوت", "متوقف", "#91A0B5")
        layout.addWidget(self.asr_card, 0, 0)
        layout.addWidget(self.llm_card, 0, 1)
        layout.addWidget(self.tts_card, 0, 2)
        layout.addWidget(self.audio_card, 0, 3)
        return container

    def _build_conversation_panel(self):
        panel = QFrame()
        panel.setObjectName("panel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(16)
        top = QHBoxLayout()
        title = QLabel("گفت‌وگوی جاری")
        title.setObjectName("sectionTitle")
        self.conversation_state = QLabel("هنوز مکالمه‌ای شروع نشده است")
        self.conversation_state.setObjectName("mutedText")
        top.addWidget(title)
        top.addStretch()
        top.addWidget(self.conversation_state)
        layout.addLayout(top)
        self.transcript = QTextBrowser()
        self.transcript.setObjectName("transcript")
        self.transcript.setOpenExternalLinks(False)
        self.transcript.setHtml(
            '<div style="text-align:center; padding:55px 20px;">'
            '<div style="font-size:28px; color:#E7ECF5;">به دستیار صوتی خوش آمدید</div>'
            '<p style="font-size:15px; color:#8996AA; margin-top:16px;">'
            'برای شروع مکالمه، دکمه شروع را انتخاب کنید.</p></div>'
        )
        layout.addWidget(self.transcript, 1)
        audio_box = QFrame()
        audio_box.setObjectName("audioBox")
        audio_layout = QVBoxLayout(audio_box)
        audio_layout.setContentsMargins(18, 14, 18, 14)
        audio_layout.setSpacing(10)
        audio_title = QLabel("وضعیت دریافت و پخش صوت")
        audio_title.setObjectName("mutedText")
        self.audio_state = QLabel("در انتظار شروع مکالمه")
        self.audio_state.setObjectName("audioState")
        self.audio_meter = QProgressBar()
        self.audio_meter.setObjectName("audioMeter")
        self.audio_meter.setRange(0, 100)
        self.audio_meter.setValue(0)
        self.audio_meter.setTextVisible(False)
        self.audio_meter.setFixedHeight(8)
        audio_layout.addWidget(audio_title)
        audio_layout.addWidget(self.audio_state)
        audio_layout.addWidget(self.audio_meter)
        layout.addWidget(audio_box)
        buttons = QHBoxLayout()
        buttons.setSpacing(12)
        self.start_button = QPushButton("▶  شروع مکالمه")
        self.start_button.setObjectName("primaryButton")
        self.start_button.setMinimumHeight(48)
        self.start_button.clicked.connect(self._start_conversation)
        self.end_button = QPushButton("■  پایان مکالمه")
        self.end_button.setObjectName("dangerButton")
        self.end_button.setMinimumHeight(48)
        self.end_button.setEnabled(False)
        self.end_button.clicked.connect(self._end_conversation)
        buttons.addWidget(self.start_button)
        buttons.addWidget(self.end_button)
        layout.addLayout(buttons)

        text_entry = QHBoxLayout()
        self.text_input = QLineEdit()
        self.text_input.setPlaceholderText("پیام خود را بنویسید یا فرمانی مانند /status وارد کنید...")
        self.text_input.returnPressed.connect(self._submit_text)
        self.send_text_button = QPushButton("ارسال")
        self.send_text_button.clicked.connect(self._submit_text)
        text_entry.addWidget(self.text_input, 1)
        text_entry.addWidget(self.send_text_button)
        layout.addLayout(text_entry)
        mode_box = QFrame()
        mode_box.setObjectName("modeBox")
        mode_layout = QVBoxLayout(mode_box)
        mode_layout.setContentsMargins(14, 10, 14, 10)
        mode_layout.setSpacing(8)
        mode_title = QLabel("کنترل حالت‌های دستیار")
        mode_title.setObjectName("modeTitle")
        mode_layout.addWidget(mode_title)
        mode_grid = QGridLayout()
        mode_grid.setContentsMargins(0, 0, 0, 0)
        mode_grid.setHorizontalSpacing(24)
        mode_grid.setVerticalSpacing(8)
        self.mode_checks = {}
        mode_items = [
            ("text_input", "ورودی متنی"),
            ("voice_input", "ورودی صوتی"),
            ("text_output", "خروجی متنی"),
            ("voice_output", "خروجی صوتی"),
        ]
        for index, (key, label) in enumerate(mode_items):
            checkbox = QCheckBox(label)
            checkbox.setObjectName("modeCheck")
            checkbox.setChecked(self.modes.get(key))
            checkbox.toggled.connect(
                lambda checked, mode_key=key: self._on_mode_toggled(mode_key, checked)
            )
            self.mode_checks[key] = checkbox
            mode_grid.addWidget(checkbox, index // 2, index % 2)
        mode_layout.addLayout(mode_grid)
        layout.addWidget(mode_box)
        self.mode_status = QLabel("")
        self.mode_status.setObjectName("mutedText")
        layout.addWidget(self.mode_status)
        self._refresh_mode_status()
        return panel

    def _build_history_panel(self):
        panel = QFrame()
        panel.setObjectName("panel")
        panel.setMinimumWidth(250)
        panel.setMaximumWidth(360)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(18, 20, 18, 20)
        layout.setSpacing(14)
        title = QLabel("مکالمات اخیر")
        title.setObjectName("sectionTitle")
        layout.addWidget(title)
        description = QLabel("فهرست مکالمات")
        description.setObjectName("mutedText")
        layout.addWidget(description)
        self.new_conversation_button = QPushButton("＋  مکالمه جدید")
        self.new_conversation_button.setObjectName("settingsButton")
        self.new_conversation_button.clicked.connect(self._new_conversation)
        layout.addWidget(self.new_conversation_button)
        self.history_list = QListWidget()
        self.history_list.setObjectName("historyList")
        self.history_list.itemClicked.connect(self._open_history_item)
        layout.addWidget(self.history_list, 1)
        self.history_note = QLabel("مکالمات به‌صورت محلی در پایگاه داده ذخیره می‌شوند.")
        self.history_note.setObjectName("smallNote")
        self.history_note.setWordWrap(True)
        layout.addWidget(self.history_note)
        return panel

    def _build_footer(self):
        footer = QFrame()
        footer.setObjectName("footer")
        layout = QHBoxLayout(footer)
        layout.setContentsMargins(12, 8, 12, 8)
        self.footer_status = QLabel("وضعیت برنامه: آماده")
        self.footer_status.setObjectName("mutedText")
        version = QLabel("نسخه رابط کاربری: 0.2")
        version.setObjectName("mutedText")
        layout.addWidget(self.footer_status)
        layout.addStretch()
        layout.addWidget(version)
        return footer

    def _append_message(self, speaker, message, color):
        safe = html.escape(message).replace("\n", "<br>")
        self.transcript.append(
            f'<div style="margin:12px 4px; padding:12px 15px; '
            f'background:#17263A; border:1px solid #344B68; border-radius:9px;">'
            f'<div style="color:{color}; font-weight:700; margin-bottom:6px;">{speaker}</div>'
            f'<div style="color:#E8EEF7; line-height:1.7;">{safe}</div></div>'
        )
        self.transcript.verticalScrollBar().setValue(
            self.transcript.verticalScrollBar().maximum()
        )

    @staticmethod
    def _set_device_badge(label, title, available, device_name=None):
        if available:
            detail = f" ({device_name})" if device_name else ""
            label.setText(f"{title}: متصل{detail}")
            label.setStyleSheet(
                "color:#35C98A; background:#17372F; border:1px solid #28634F; "
                "border-radius:8px; padding:5px 8px; font-weight:600;"
            )
        else:
            label.setText(f"{title}: قطع اتصال")
            label.setStyleSheet(
                "color:#F06A75; background:#3B2029; border:1px solid #713543; "
                "border-radius:8px; padding:5px 8px; font-weight:600;"
            )

    def _on_audio_devices_changed(self):
        # Debounce the paired input/output notifications emitted by Windows.
        QTimer.singleShot(500, self._apply_audio_device_change)

    def _apply_audio_device_change(self):
        if not self.is_conversation_active:
            try:
                # PortAudio caches its device table; reinitialize it after hot-plug.
                refresh_portaudio_devices()
            except Exception as exc:
                print(f"Audio device refresh failed: {exc}")
        self._refresh_audio_status()

    def _refresh_audio_status(self):
        status = get_audio_device_status()
        input_info = status["input"]
        output_info = status["output"]
        self._audio_input_available = bool(input_info["available"])
        self._audio_output_available = bool(output_info["available"])
        both_available = self._audio_input_available and self._audio_output_available

        self._set_device_badge(
            self.mic_badge, "🎤 میکروفون", self._audio_input_available,
            input_info.get("name")
        )
        self._set_device_badge(
            self.output_badge, "🔊 خروجی", self._audio_output_available,
            output_info.get("name")
        )
        self._set_device_badge(
            self.headset_badge, "🎧 تجهیزات صوتی", both_available
        )
        if not both_available:
            missing = []
            if not self._audio_input_available:
                missing.append("میکروفون")
            if not self._audio_output_available:
                missing.append("خروجی صدا")
            self.headset_badge.setToolTip("دستگاه در دسترس نیست: " + " و ".join(missing))
        else:
            self.headset_badge.setToolTip(
                f"ورودی: {input_info.get('name')} | خروجی: {output_info.get('name')}"
            )

        required_devices_ready = (
            (not self.modes.get("voice_input") or self._audio_input_available)
            and (not self.modes.get("voice_output") or self._audio_output_available)
        )
        has_input_mode = self.modes.get("text_input") or self.modes.get("voice_input")
        if not self.is_conversation_active:
            self.start_button.setEnabled(required_devices_ready and has_input_mode)
            if required_devices_ready:
                self.footer_status.setText("وضعیت برنامه: آماده")
            else:
                self.audio_state.setText("دستگاه صوتی موردنیاز در دسترس نیست.")
                self.footer_status.setText("وضعیت برنامه: دستگاه صوتی در دسترس نیست")

    def _open_audio_settings(self):
        if self.is_conversation_active:
            self.conversation_state.setText("برای آزمایش تجهیزات، ابتدا مکالمه را پایان دهید.")
            return
        AudioSettingsDialog(self).exec()

    def _start_conversation(self):
        if self.session is not None and self.session.isRunning():
            return
        self._refresh_audio_status()
        if not (self.modes.get("text_input") or self.modes.get("voice_input")):
            self._append_message("سیستم", "هر دو ورودی متن و صوت غیرفعال هستند. ابتدا یکی را فعال کنید.", "#F06A75")
            return
        if self.modes.get("voice_input") and not self._audio_input_available:
            self._append_message("سیستم", "میکروفون در دسترس نیست. ورودی صوتی را غیرفعال کنید یا دستگاه را بررسی کنید.", "#F06A75")
            return
        if self.modes.get("voice_output") and not self._audio_output_available:
            self._append_message("سیستم", "خروجی صدا در دسترس نیست. خروجی صوتی را غیرفعال کنید یا دستگاه را بررسی کنید.", "#F06A75")
            return
        is_new_conversation = self.current_conversation_id is None
        if is_new_conversation:
            self.current_conversation_id = self.store.create_conversation()
            self._refresh_history_list()
        context_messages = self.store.get_recent_context(
            self.current_conversation_id, limit=20
        )
        if is_new_conversation:
            self.transcript.clear()
        self._append_message("سیستم", "در حال راه‌اندازی دستیار...", "#60A5FA")
        self.is_conversation_active = True
        self.new_conversation_button.setEnabled(False)
        self.history_list.setEnabled(False)
        self.start_button.setEnabled(False)
        self.end_button.setEnabled(True)
        self.settings_button.setEnabled(False)
        self.ready_badge.setText("●  در حال اتصال")
        self.ready_badge.setStyleSheet("color:#F5B942;")
        self.footer_status.setText("وضعیت برنامه: در حال راه‌اندازی")
        self.session = VoiceSession(self, context_messages=context_messages, modes=self.modes)
        self.session.status_changed.connect(self._on_status)
        self.session.service_changed.connect(self._on_service_status)
        self.session.transcript_received.connect(self._on_transcript)
        self.session.answer_received.connect(self._on_answer)
        self.session.level_changed.connect(self.audio_meter.setValue)
        self.session.session_error.connect(self._on_error)
        self.session.session_finished.connect(self._on_session_finished)
        self.session.command_text_received.connect(self._on_command_text)
        self.session.command_received.connect(self._on_command_response)
        self.session.start()

    def _refresh_mode_status(self):
        if not hasattr(self, "mode_status"):
            return
        labels = [
            ("ورودی متن", "text_input"),
            ("ورودی صوت", "voice_input"),
            ("خروجی متن", "text_output"),
            ("خروجی صوت", "voice_output"),
        ]
        for key, checkbox in getattr(self, "mode_checks", {}).items():
            enabled = self.modes.get(key)
            if checkbox.isChecked() != enabled:
                checkbox.setChecked(enabled)
        self.mode_status.setText("حالت‌ها: " + " | ".join(
            f"{label}: {'روشن' if self.modes.get(key) else 'خاموش'}"
            for label, key in labels
        ))

    def _on_mode_toggled(self, key, enabled):
        if self.modes.get(key) == bool(enabled):
            return
        self.modes.set(key, enabled)
        self._refresh_mode_status()
        self._refresh_audio_status()
        if self.is_conversation_active and key in {"voice_input", "voice_output"}:
            self._append_message(
                "سیستم",
                "تنظیم صوتی ذخیره شد؛ برای اعمال آن، مکالمه در حال اجرا متوقف می‌شود. "
                "پس از توقف، دوباره شروع مکالمه را انتخاب کنید.",
                "#F5B942",
            )
            self._end_conversation()

    def _submit_text(self):
        text = self.text_input.text().strip()
        if not text:
            return
        self.text_input.clear()

        if text.startswith("/"):
            result = handle_slash_command(text, self.modes)
            self._append_message("شما", text, "#60A5FA")
            self._append_message("سیستم", result.response, "#F5B942")
            self._refresh_mode_status()
            self._refresh_audio_status()
            if result.command in {"voicein", "voiceout"} and self.is_conversation_active:
                self._append_message(
                    "سیستم",
                    "تنظیم صوتی ذخیره شد؛ برای اعمال آن، مکالمه را پایان دهید و دوباره شروع کنید.",
                    "#F5B942",
                )
                self._end_conversation()
            return

        if not self.modes.get("text_input"):
            self._append_message("سیستم", "ورودی متنی غیرفعال است. برای فعال‌سازی /textin on را وارد کنید.", "#F06A75")
            return
        if self.session is None or not self.session.isRunning():
            self._append_message("سیستم", "برای ارسال پیام، ابتدا دستیار را با دکمه شروع مکالمه راه‌اندازی کنید.", "#F5B942")
            return
        self.session.submit_text(text)

    def _on_command_text(self, text):
        self._append_message("شما", text, "#60A5FA")

    def _on_command_response(self, response):
        self._append_message("سیستم", response, "#F5B942")
        self._refresh_mode_status()
        self._refresh_audio_status()

    def _on_status(self, message):
        self.audio_state.setText(message)
        self.conversation_state.setText(message)
        self.footer_status.setText(f"وضعیت برنامه: {message}")

    def _on_service_status(self, service, status, tone):
        cards = {
            "ASR": self.asr_card,
            "LLM": self.llm_card,
            "TTS": self.tts_card,
            "AUDIO": self.audio_card,
        }
        colors = {
            "success": "#35C98A",
            "muted": "#91A0B5",
            "warning": "#F5B942",
            "error": "#F06A75",
        }
        if service in cards:
            cards[service].set_status(status, colors.get(tone, "#E8EEF7"))

    def _on_transcript(self, text):
        self._append_message("شما", text, "#60A5FA")
        if self.current_conversation_id:
            self.store.add_message(self.current_conversation_id, "user", text)
            self._refresh_history_list()

    def _on_answer(self, text):
        if self.modes.get("text_output"):
            self._append_message("دستیار", text, "#35C98A")
        if self.current_conversation_id:
            self.store.add_message(self.current_conversation_id, "assistant", text)
            self._refresh_history_list()

    def _refresh_history_list(self):
        if not hasattr(self, "history_list"):
            return
        self.history_list.clear()
        for conversation in self.store.list_conversations():
            stamp = conversation["updated_at"].replace("T", " ")[:16]
            count = conversation["message_count"]
            item = QListWidgetItem(
                f'{conversation["title"]}\n{stamp}  |  {count} پیام'
            )
            item.setData(Qt.ItemDataRole.UserRole, conversation["id"])
            item.setToolTip(conversation["title"])
            self.history_list.addItem(item)
            if conversation["id"] == self.current_conversation_id:
                self.history_list.setCurrentItem(item)

    def _new_conversation(self):
        if self.is_conversation_active:
            return
        self.current_conversation_id = None
        self.history_list.clearSelection()
        self.transcript.clear()
        self.transcript.setHtml(
            '<div style="text-align:center; padding:55px 20px;">'
            '<div style="font-size:28px; color:#E7ECF5;">مکالمه جدید</div>'
            '<p style="font-size:15px; color:#8996AA; margin-top:16px;">'
            'برای شروع، دکمه شروع مکالمه را انتخاب کنید.</p></div>'
        )
        self.conversation_state.setText("مکالمه جدید آماده شروع است")

    def _open_history_item(self, item):
        if self.is_conversation_active:
            self.conversation_state.setText("برای بازکردن تاریخچه، ابتدا مکالمه جاری را پایان دهید.")
            return
        conversation_id = item.data(Qt.ItemDataRole.UserRole)
        messages = self.store.get_messages(conversation_id)
        self.current_conversation_id = conversation_id
        self.transcript.clear()
        for message in messages:
            if message["role"] == "user":
                self._append_message("شما", message["content"], "#60A5FA")
            else:
                self._append_message("دستیار", message["content"], "#35C98A")
        self.conversation_state.setText("مکالمه ذخیره‌شده؛ برای ادامه، شروع مکالمه را بزنید.")
        self.footer_status.setText("وضعیت برنامه: تاریخچه بازیابی شد")

    def _on_error(self, message):
        self._append_message("خطا", message.splitlines()[0], "#F06A75")
        self.audio_state.setText("خطا در اجرای سرویس‌ها؛ جزئیات در کنسول")
        self.footer_status.setText("وضعیت برنامه: خطا")
        print(message)

    def _on_session_finished(self):
        self.is_conversation_active = False
        self.start_button.setEnabled(True)
        self.end_button.setEnabled(False)
        self.settings_button.setEnabled(True)
        self.new_conversation_button.setEnabled(True)
        self.history_list.setEnabled(True)
        self.ready_badge.setText("●  آماده به کار")
        self.ready_badge.setStyleSheet("color:#35C98A;")
        self.audio_meter.setValue(0)
        if self.session and self.session.isRunning():
            self.session.wait(1000)
        self.session = None
        self.conversation_state.setText("مکالمه پایان یافت")
        self.audio_state.setText("در انتظار شروع مکالمه")
        self.footer_status.setText("وضعیت برنامه: آماده")
        if self.current_conversation_id:
            self.store.end_conversation(self.current_conversation_id)
        self._refresh_history_list()
        self._refresh_mode_status()
        self._refresh_audio_status()

    def _end_conversation(self):
        if self.session is not None:
            self.audio_state.setText("در حال توقف مکالمه...")
            self.end_button.setEnabled(False)
            self.session.stop()

    def closeEvent(self, event):
        if self.session is not None and self.session.isRunning():
            self.session.stop()
            self.session.wait(5000)
        event.accept()

    def _load_theme(self):
        theme_path = Path(__file__).parent / "styles" / "dark_theme.qss"
        if theme_path.exists():
            self.setStyleSheet(theme_path.read_text(encoding="utf-8"))
        self.setFont(QFont("Segoe UI", 10))
