$ErrorActionPreference = 'Stop'

$Project = 'F:\behnam\ai\JiraVoiceAssistant'
Set-Location -LiteralPath $Project

$GitHeadPath = Join-Path $PSScriptRoot '.git\HEAD'
if (-not (Test-Path -LiteralPath $GitHeadPath)) {
    throw "Git HEAD file not found: $GitHeadPath"
}
$HeadContent = (Get-Content -LiteralPath $GitHeadPath -Raw).Trim()
if ($HeadContent -match '^ref:\s+refs/heads/(.+)$') {
    $Branch = $Matches[1]
}
else {
    throw "Repository is in detached HEAD state. Cannot verify development branch."
}
if ($Branch -cne 'feature/desktop-ui') {
    throw "Expected branch feature/desktop-ui, current branch: $Branch"
}

$ControllerDir = Join-Path $Project 'core'
New-Item -ItemType Directory -Force -Path $ControllerDir | Out-Null

$Controller = @'
import json
import subprocess
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from math import gcd

import numpy as np
import sounddevice as sd
import soundfile as sf
from scipy.signal import resample_poly
from PySide6.QtCore import QThread, Signal

BASE = Path(__file__).resolve().parent.parent
SCRIPTS = BASE / "scripts"
AUDIO_DIR = BASE / "data" / "audio" / "conversations"
CONFIG_FILE = BASE / "data" / "settings" / "audio.json"

ASR_PYTHON = BASE / ".venv" / "Scripts" / "python.exe"
TTS_PYTHON = BASE / ".venv-tts" / "Scripts" / "python.exe"
WORKER_SPECS = (
    ("ASR", ASR_PYTHON, "asr_worker.py"),
    ("LLM", ASR_PYTHON, "gemma_worker.py"),
    ("TTS", TTS_PYTHON, "tts_worker.py"),
)


def read_audio_config():
    try:
        data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


class VoiceSession(QThread):
    status_changed = Signal(str)
    service_changed = Signal(str, str, str)
    transcript_received = Signal(str)
    answer_received = Signal(str)
    level_changed = Signal(int)
    session_error = Signal(str)
    session_finished = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._stop_event = threading.Event()
        self._process_lock = threading.Lock()
        self._workers = {}
        self._config = read_audio_config()
        self._input_device = self._config.get("input_device")
        self._output_device = self._config.get("output_device")
        self._gain = max(0.5, min(3.0, float(self._config.get("input_gain", 100)) / 100.0))
        self._volume = max(0.0, min(1.0, float(self._config.get("output_volume", 70)) / 100.0))
        self._sample_rate = 48000
        self._channels = 1

    def stop(self):
        self._stop_event.set()
        try:
            sd.stop()
        except Exception:
            pass
        # Terminating active workers interrupts a pending blocking JSON read
        # (for example, while Ollama is still generating a response).
        with self._process_lock:
            for process in list(self._workers.values()):
                try:
                    if process.poll() is None:
                        process.terminate()
                except Exception:
                    pass

    def _load_devices(self):
        devices = sd.query_devices()
        if self._input_device is None:
            default = sd.default.device[0]
            self._input_device = int(default) if default is not None and int(default) >= 0 else None
        if self._output_device is None:
            default = sd.default.device[1]
            self._output_device = int(default) if default is not None and int(default) >= 0 else None

        if self._input_device is None:
            candidates = [i for i, d in enumerate(devices) if int(d["max_input_channels"]) > 0]
            self._input_device = candidates[0] if candidates else None
        if self._output_device is None:
            candidates = [i for i, d in enumerate(devices) if int(d["max_output_channels"]) > 0]
            self._output_device = candidates[0] if candidates else None

        if self._input_device is None:
            raise RuntimeError("No microphone input device is available. Open Audio Settings.")
        if self._output_device is None:
            raise RuntimeError("No audio output device is available. Open Audio Settings.")

        input_info = sd.query_devices(self._input_device)
        output_info = sd.query_devices(self._output_device)
        if int(input_info["max_input_channels"]) < 1:
            raise RuntimeError("The selected input device is not an input device.")
        if int(output_info["max_output_channels"]) < 1:
            raise RuntimeError("The selected output device is not an output device.")
        self._sample_rate = int(input_info["default_samplerate"])
        self.service_changed.emit("AUDIO", "آماده", "success")

    def _start_worker(self, name, executable, script):
        if not executable.is_file():
            raise FileNotFoundError(f"{name} Python executable not found: {executable}")
        process = subprocess.Popen(
            [str(executable), str(SCRIPTS / script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        with self._process_lock:
            self._workers[name] = process

        line = process.stdout.readline()
        if not line:
            raise RuntimeError(f"{name} worker exited without a startup response.")
        result = json.loads(line)
        if not result.get("ok"):
            raise RuntimeError(f"{name} startup failed: {result.get('error', result)}")
        self.service_changed.emit(name, "آماده", "success")

    def _request(self, name, payload):
        with self._process_lock:
            process = self._workers.get(name)
        if process is None or process.poll() is not None:
            raise RuntimeError(f"{name} worker is not running.")
        process.stdin.write(json.dumps(payload, ensure_ascii=True) + "\n")
        process.stdin.flush()
        line = process.stdout.readline()
        if not line:
            raise RuntimeError(f"{name} worker returned no response.")
        result = json.loads(line)
        if not result.get("ok"):
            raise RuntimeError(f"{name}: {result.get('error', result)}")
        return result

    def _record_segment(self):
        chunks = []
        callback_error = []

        def callback(indata, frames, time_info, status):
            if status:
                # PortAudio status is diagnostic; retain audio if present.
                pass
            chunks.append(indata.copy())
            if chunks:
                chunk = chunks[-1]
                rms = float(np.sqrt(np.mean(np.square(chunk, dtype=np.float64))))
                self.level_changed.emit(min(100, int(rms * self._gain * 100)))

        info = sd.query_devices(self._input_device)
        rate = int(info["default_samplerate"])
        self.status_changed.emit("در حال دریافت صدا؛ صحبت کنید...")
        stream = sd.InputStream(
            device=self._input_device,
            samplerate=rate,
            channels=1,
            dtype="float32",
            callback=callback,
        )
        try:
            stream.start()
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline and not self._stop_event.wait(0.05):
                pass
        finally:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

        if self._stop_event.is_set():
            return None
        if not chunks:
            return None

        audio = np.concatenate(chunks, axis=0).reshape(-1)
        audio = np.clip(audio * self._gain, -1.0, 1.0).astype(np.float32)
        if audio.size < int(rate * 0.5):
            return None

        AUDIO_DIR.mkdir(parents=True, exist_ok=True)
        filename = datetime.now().strftime("user_%Y%m%d_%H%M%S_%f.wav")
        path = AUDIO_DIR / filename
        sf.write(str(path), audio, rate)
        self.level_changed.emit(0)
        return path

    def _play_audio(self, path):
        audio, rate = sf.read(str(path), dtype="float32")
        if audio.ndim == 1:
            audio = audio.reshape(-1, 1)
        target_rate = int(sd.query_devices(self._output_device)["default_samplerate"])
        if rate != target_rate:
            factor = gcd(target_rate, rate)
            audio = resample_poly(
                audio, target_rate // factor, rate // factor, axis=0
            ).astype(np.float32)
            rate = target_rate
        audio = np.clip(audio * self._volume, -1.0, 1.0).astype(np.float32)
        max_channels = int(sd.query_devices(self._output_device)["max_output_channels"])
        if max_channels < audio.shape[1]:
            audio = audio[:, :max_channels]
        self.status_changed.emit("در حال پخش پاسخ صوتی...")
        sd.play(audio, samplerate=rate, device=self._output_device)
        # This blocks only the background QThread. The Stop button calls
        # sd.stop(), which interrupts playback without freezing the UI.
        sd.wait()
        if self._stop_event.is_set():
            sd.stop()

    def run(self):
        try:
            self.status_changed.emit("در حال آماده‌سازی سرویس‌ها...")
            self._load_devices()
            for name, executable, script in WORKER_SPECS:
                if self._stop_event.is_set():
                    return
                self.status_changed.emit(f"در حال راه‌اندازی {name}...")
                self._start_worker(name, executable, script)

            self.status_changed.emit("آماده؛ برای صحبت کردن میکروفن فعال است.")
            while not self._stop_event.is_set():
                path = self._record_segment()
                if self._stop_event.is_set():
                    break
                if path is None:
                    continue

                self.status_changed.emit("در حال تشخیص گفتار...")
                asr = self._request("ASR", {"audio_path": str(path)})
                user_text = str(asr.get("text", "")).strip()
                if not user_text:
                    self.status_changed.emit("گفتاری تشخیص داده نشد؛ دوباره صحبت کنید.")
                    continue

                self.transcript_received.emit(user_text)
                self.status_changed.emit("در حال تولید پاسخ...")
                answer_result = self._request("LLM", {"text": user_text})
                answer = str(answer_result.get("text", "")).strip()
                if not answer:
                    self.status_changed.emit("پاسخ متنی خالی دریافت شد.")
                    continue
                self.answer_received.emit(answer)

                if self._stop_event.is_set():
                    break
                self.status_changed.emit("در حال تبدیل پاسخ به گفتار...")
                speech = self._request("TTS", {
                    "text": answer,
                    "pace": 1.0,
                    "mode": "split",
                })
                if self._stop_event.is_set():
                    break
                self._play_audio(speech["output_path"])

        except Exception as exc:
            if not self._stop_event.is_set():
                self.session_error.emit(f"{exc}\n\n{traceback.format_exc()}")
        finally:
            self._stop_event.set()
            try:
                sd.stop()
            except Exception:
                pass
            with self._process_lock:
                processes = list(self._workers.items())
                self._workers.clear()
            for name, process in processes:
                try:
                    if process.poll() is None:
                        process.terminate()
                        try:
                            process.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            process.kill()
                    self.service_changed.emit(name, "متوقف", "muted")
                except Exception:
                    pass
            self.level_changed.emit(0)
            self.session_finished.emit()
'@

$MainWindow = @'
import html
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QPushButton, QFrame, QListWidget, QListWidgetItem,
    QTextBrowser, QProgressBar
)

from ui.audio_settings import AudioSettingsDialog
from core.voice_controller import VoiceSession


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
        self._build_ui()
        self._load_theme()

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
        self.settings_button = QPushButton("⚙  تنظیمات صوتی")
        self.settings_button.setObjectName("settingsButton")
        self.settings_button.clicked.connect(self._open_audio_settings)
        layout.addLayout(brand)
        layout.addStretch()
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
        self.history_list = QListWidget()
        self.history_list.setObjectName("historyList")
        layout.addWidget(self.history_list, 1)
        self.history_note = QLabel("ذخیره دائمی و بازیابی مکالمات در مرحله بعد افزوده می‌شود.")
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

    def _open_audio_settings(self):
        if self.is_conversation_active:
            self.conversation_state.setText("برای آزمایش تجهیزات، ابتدا مکالمه را پایان دهید.")
            return
        AudioSettingsDialog(self).exec()

    def _start_conversation(self):
        if self.session is not None and self.session.isRunning():
            return
        self.transcript.clear()
        self._append_message("سیستم", "در حال راه‌اندازی سرویس‌های صوتی...", "#60A5FA")
        self.is_conversation_active = True
        self.start_button.setEnabled(False)
        self.end_button.setEnabled(True)
        self.settings_button.setEnabled(False)
        self.ready_badge.setText("●  در حال اتصال")
        self.ready_badge.setStyleSheet("color:#F5B942;")
        self.footer_status.setText("وضعیت برنامه: در حال راه‌اندازی")
        self.session = VoiceSession(self)
        self.session.status_changed.connect(self._on_status)
        self.session.service_changed.connect(self._on_service_status)
        self.session.transcript_received.connect(self._on_transcript)
        self.session.answer_received.connect(self._on_answer)
        self.session.level_changed.connect(self.audio_meter.setValue)
        self.session.session_error.connect(self._on_error)
        self.session.session_finished.connect(self._on_session_finished)
        self.session.start()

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

    def _on_answer(self, text):
        self._append_message("دستیار", text, "#35C98A")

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
        self.ready_badge.setText("●  آماده به کار")
        self.ready_badge.setStyleSheet("color:#35C98A;")
        self.audio_meter.setValue(0)
        if self.session and self.session.isRunning():
            self.session.wait(1000)
        self.session = None
        self.conversation_state.setText("مکالمه پایان یافت")
        self.audio_state.setText("در انتظار شروع مکالمه")
        self.footer_status.setText("وضعیت برنامه: آماده")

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
'@

$Theme = @'
* {
    color: #E8EEF7;
    font-family: "Segoe UI", "Tahoma";
    font-size: 10pt;
}
QMainWindow, QDialog, QWidget#root {
    background-color: #111827;
    color: #E8EEF7;
}
QWidget { color: #E8EEF7; }
QLabel { color: #E8EEF7; background: transparent; }
QFrame#header, QFrame#panel, QFrame#statusCard, QFrame#audioBox, QFrame#footer {
    background-color: #172235;
    border: 1px solid #3B506B;
    border-radius: 12px;
}
QFrame#header { background-color: #18263A; border-color: #435B78; }
QFrame#statusCard { background-color: #1A293D; border-color: #3C526E; }
QFrame#audioBox { background-color: #142033; border-color: #344B68; }
QFrame#footer { background-color: #151F2E; border-color: #33465F; }
QLabel#pageTitle { color: #F1F5FB; font-size: 20pt; font-weight: 700; }
QLabel#sectionTitle { color: #F1F5FB; font-size: 13pt; font-weight: 700; }
QLabel#mutedText, QLabel#smallNote { color: #9AAAC0; }
QLabel#statusValue { color: #35C98A; font-size: 11pt; font-weight: 700; }
QLabel#readyBadge { color: #35C98A; font-weight: 700; padding: 7px 12px; }
QLabel#audioState { color: #DCE7F5; font-weight: 600; }
QPushButton {
    color: #F8FAFC; background-color: #26364D;
    border: 1px solid #405873; border-radius: 8px; padding: 9px 14px;
}
QPushButton:hover { background-color: #344B68; border-color: #6684A8; }
QPushButton:disabled { color: #8492A6; background-color: #202B3B; border-color: #34465D; }
QPushButton#primaryButton { background-color: #1769B0; border: 1px solid #398BE5; font-weight: 700; }
QPushButton#primaryButton:hover { background-color: #287FCB; }
QPushButton#dangerButton { background-color: #7D303D; border: 1px solid #B84C5D; font-weight: 700; }
QPushButton#dangerButton:hover { background-color: #963B4B; }
QPushButton#settingsButton { background-color: #22334A; }
QTextBrowser#transcript {
    color: #E8EEF7; background-color: #111C2B;
    border: 1px solid #354B66; border-radius: 10px; padding: 10px;
}
QListWidget#historyList {
    color: #E8EEF7; background-color: #111C2B;
    border: 1px solid #354B66; border-radius: 9px; padding: 5px;
}
QListWidget::item { color: #E8EEF7; padding: 10px; border-bottom: 1px solid #2C4058; }
QListWidget::item:selected { color: #FFFFFF; background-color: #245A91; border-radius: 5px; }
QProgressBar {
    color: #FFFFFF; background-color: #26364B;
    border: 1px solid #40536D; border-radius: 4px; text-align: center;
}
QProgressBar::chunk { background-color: #35C98A; border-radius: 3px; }
QComboBox, QLineEdit, QTextEdit, QPlainTextEdit {
    color: #F1F5F9; background-color: #1E293B;
    border: 1px solid #475569; border-radius: 6px; padding: 7px;
}
QComboBox QAbstractItemView {
    color: #F1F5F9; background-color: #1E293B;
    selection-color: #FFFFFF; selection-background-color: #2563EB;
}
QSlider::groove:horizontal { height: 6px; background: #334155; border-radius: 3px; }
QSlider::handle:horizontal { width: 16px; margin: -5px 0; border-radius: 8px; background: #60A5FA; }
QToolTip { color: #FFFFFF; background-color: #26364D; border: 1px solid #64748B; padding: 5px; }
QScrollBar:vertical { background: #111827; width: 10px; }
QScrollBar::handle:vertical { background: #475569; min-height: 25px; border-radius: 5px; }
'@

$Files = @{
    'core\voice_controller.py' = $Controller
    'ui\main_window.py' = $MainWindow
    'ui\styles\dark_theme.qss' = $Theme
}

$BackupRoot = Join-Path $Project ("backups\desktop-ui-" + (Get-Date -Format 'yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Force -Path $BackupRoot | Out-Null

foreach ($RelativePath in $Files.Keys) {
    $Target = Join-Path $Project $RelativePath
    $Parent = Split-Path -Parent $Target
    New-Item -ItemType Directory -Force -Path $Parent | Out-Null

    if (Test-Path -LiteralPath $Target) {
        $Backup = Join-Path $BackupRoot $RelativePath
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Backup) | Out-Null
        Copy-Item -LiteralPath $Target -Destination $Backup
    }

    Set-Content -LiteralPath $Target -Value $Files[$RelativePath] -Encoding UTF8
}

$Python = Join-Path $Project '.venv-tts\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $Python)) {
    throw "UI Python environment not found: $Python"
}
$AsrPython = Join-Path $Project '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $AsrPython)) {
    throw "ASR Python environment not found: $AsrPython"
}

Push-Location $Project
try {
    & $Python -m py_compile 'core\voice_controller.py' 'ui\main_window.py'
    if ($LASTEXITCODE -ne 0) { throw "Python syntax validation failed." }

    & $Python -c "import PySide6, numpy, sounddevice, soundfile, scipy; print('UI environment dependencies: OK')"
    if ($LASTEXITCODE -ne 0) { throw "UI environment is missing one or more runtime dependencies." }

    & $AsrPython -c "import numpy, sounddevice, soundfile, scipy, sherpa_onnx; print('ASR environment dependencies: OK')"
    if ($LASTEXITCODE -ne 0) { throw "ASR environment is missing one or more worker dependencies." }

    Write-Host ''
    Write-Host '========== DESKTOP UI PATCH APPLIED ==========' -ForegroundColor Green
    Write-Host "Backup: $BackupRoot"
    Write-Host 'Branch: feature/desktop-ui'
    Write-Host 'Python syntax and dependency checks passed.'
    Write-Host 'Run: .\run_ui.ps1'
}
finally {
    Pop-Location
}


