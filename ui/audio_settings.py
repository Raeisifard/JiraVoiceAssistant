import json
import math
from pathlib import Path

import numpy as np
import sounddevice as sd

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QPushButton,
    QComboBox, QSlider, QProgressBar, QGroupBox, QMessageBox, QSizePolicy,
    QTabWidget, QCheckBox, QWidget
)

BASE = Path(__file__).resolve().parent.parent
CONFIG_FILE = BASE / "data" / "settings" / "audio.json"


class AudioSettingsDialog(QDialog):
    def __init__(self, parent=None, modes=None, on_modes_changed=None):
        super().__init__(parent)
        self.setWindowTitle("تنظیمات دستیار")
        self.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self.setFixedSize(680, 620)
        self.modes = modes
        self.on_modes_changed = on_modes_changed
        self.mode_checks = {}

        self.input_stream = None
        self.recorded_chunks = []
        self.recorded_audio = None
        self.recorded_rate = None
        self.level = 0.0
        self.recording = False
        self.gain = 1.0
        self.input_rate = 48000
        self._build_ui()
        self._load_config()
        self._refresh_devices()

        self.level_timer = QTimer(self)
        self.level_timer.timeout.connect(self._update_level)
        self.level_timer.start(60)

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(8)

        title = QLabel("تنظیمات میکروفون و هدست")
        title.setObjectName("title")
        root.addWidget(title)

        subtitle = QLabel("انتخاب دستگاه‌ها و بررسی دریافت و پخش صدا")
        subtitle.setObjectName("muted")
        root.addWidget(subtitle)

        self.tabs = QTabWidget()
        self.audio_page = QWidget()
        audio_layout = QVBoxLayout(self.audio_page)
        audio_layout.setContentsMargins(8, 8, 8, 8)
        audio_layout.setSpacing(8)
        self.tabs.addTab(self.audio_page, "تنظیمات صوتی")
        root.addWidget(self.tabs)

        # Input section: compact two-column controls.
        input_group = QGroupBox("ورودی صدا | میکروفون")
        grid = QGridLayout(input_group)
        grid.setContentsMargins(12, 12, 12, 10)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(7)

        grid.addWidget(QLabel("دستگاه ورودی"), 0, 0)
        self.input_combo = QComboBox()
        self.input_combo.setMinimumHeight(32)
        self.input_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        grid.addWidget(self.input_combo, 0, 1, 1, 3)

        self.level_label = QLabel("سطح دریافت صدا: ۰٪")
        grid.addWidget(self.level_label, 1, 0, 1, 2)
        self.input_count_label = QLabel("ورودی‌ها: در حال بررسی")
        self.input_count_label.setObjectName("muted")
        self.input_count_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        grid.addWidget(self.input_count_label, 1, 2, 1, 2)

        self.level_bar = QProgressBar()
        self.level_bar.setRange(0, 100)
        self.level_bar.setTextVisible(False)
        self.level_bar.setFixedHeight(10)
        grid.addWidget(self.level_bar, 2, 0, 1, 4)

        self.gain_label = QLabel("تقویت نرم‌افزاری: ۱۰۰٪")
        grid.addWidget(self.gain_label, 3, 0, 1, 2)
        self.threshold_label = QLabel("آستانه: ۵٪")
        self.threshold_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        grid.addWidget(self.threshold_label, 3, 2, 1, 2)

        self.gain_slider = QSlider(Qt.Orientation.Horizontal)
        self.gain_slider.setRange(50, 300)
        self.gain_slider.setValue(100)
        self.gain_slider.valueChanged.connect(self._gain_changed)
        grid.addWidget(self.gain_slider, 4, 0, 1, 2)

        self.threshold_slider = QSlider(Qt.Orientation.Horizontal)
        self.threshold_slider.setRange(1, 50)
        self.threshold_slider.setValue(5)
        self.threshold_slider.valueChanged.connect(
            lambda value: self.threshold_label.setText(f"آستانه: {value}٪")
        )
        grid.addWidget(self.threshold_slider, 4, 2, 1, 2)

        mic_buttons = QHBoxLayout()
        self.mic_test_button = QPushButton("ضبط آزمایشی میکروفن (۴ ثانیه)")
        self.mic_test_button.setObjectName("primary")
        self.mic_test_button.clicked.connect(self._start_recording)
        self.play_recording_button = QPushButton("پخش صدای ضبط‌شده")
        self.play_recording_button.setEnabled(False)
        self.play_recording_button.clicked.connect(self._play_recording)
        mic_buttons.addWidget(self.mic_test_button, 3)
        mic_buttons.addWidget(self.play_recording_button, 2)
        grid.addLayout(mic_buttons, 5, 0, 1, 4)
        audio_layout.addWidget(input_group)

        # Output section.
        output_group = QGroupBox("خروجی صدا | هدست")
        out_grid = QGridLayout(output_group)
        out_grid.setContentsMargins(12, 12, 12, 10)
        out_grid.setHorizontalSpacing(10)
        out_grid.setVerticalSpacing(7)

        out_grid.addWidget(QLabel("دستگاه خروجی"), 0, 0)
        self.output_combo = QComboBox()
        self.output_combo.setMinimumHeight(32)
        out_grid.addWidget(self.output_combo, 0, 1, 1, 3)

        self.volume_label = QLabel("حجم صدای آزمایشی: ۷۰٪")
        out_grid.addWidget(self.volume_label, 1, 0, 1, 2)
        self.output_count_label = QLabel("خروجی‌ها: در حال بررسی")
        self.output_count_label.setObjectName("muted")
        self.output_count_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        out_grid.addWidget(self.output_count_label, 1, 2, 1, 2)

        self.volume_slider = QSlider(Qt.Orientation.Horizontal)
        self.volume_slider.setRange(0, 100)
        self.volume_slider.setValue(70)
        self.volume_slider.valueChanged.connect(
            lambda value: self.volume_label.setText(f"حجم صدای آزمایشی: {value}٪")
        )
        out_grid.addWidget(self.volume_slider, 2, 0, 1, 4)

        output_buttons = QHBoxLayout()
        self.test_output_button = QPushButton("پخش صدای تست")
        self.test_output_button.setObjectName("primary")
        self.test_output_button.clicked.connect(self._play_test_tone)
        self.test_stereo_button = QPushButton("آزمایش چپ و راست")
        self.test_stereo_button.clicked.connect(self._play_stereo_test)
        output_buttons.addWidget(self.test_output_button)
        output_buttons.addWidget(self.test_stereo_button)
        out_grid.addLayout(output_buttons, 3, 0, 1, 4)
        audio_layout.addWidget(output_group)

        self.status_label = QLabel("وضعیت: آماده")
        self.status_label.setObjectName("status")
        self.status_label.setWordWrap(True)
        audio_layout.addWidget(self.status_label)

        bottom = QHBoxLayout()
        refresh_button = QPushButton("بازخوانی دستگاه‌ها")
        refresh_button.clicked.connect(self._refresh_devices)
        bottom.addWidget(refresh_button)
        bottom.addStretch(1)
        save_button = QPushButton("ذخیره تنظیمات")
        save_button.setObjectName("primary")
        save_button.clicked.connect(self._save_config)
        close_button = QPushButton("بستن")
        close_button.clicked.connect(self.close)
        bottom.addWidget(save_button)
        bottom.addWidget(close_button)
        root.addLayout(bottom)
        self._build_modes_tab()

        self.setStyleSheet("""
            QDialog, QWidget {
                background-color: #101722;
                color: #E7ECF5;
                font-family: "Segoe UI", "Tahoma";
                font-size: 9pt;
            }
            QLabel { color: #E7ECF5; background: transparent; }
            QLabel#title {
                color: #F1F5FB;
                font-size: 16pt;
                font-weight: bold;
            }
            QLabel#muted { color: #91A0B5; }
            QCheckBox {
                color: #E7ECF5;
                spacing: 10px;
                padding: 4px 2px;
            }
            QCheckBox::indicator {
                width: 18px;
                height: 18px;
                border: 1px solid #64748B;
                border-radius: 4px;
                background: #1B2A3D;
            }
            QCheckBox::indicator:checked {
                background: #16835D;
                border-color: #35C98A;
            }
            QLabel#status {
                color: #55D6A0;
                padding: 4px 2px;
                font-weight: bold;
            }
            QGroupBox {
                border: 1px solid #40536D;
                border-radius: 8px;
                margin-top: 9px;
                padding-top: 7px;
                color: #E7ECF5;
                font-weight: bold;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                right: 10px;
                padding: 0 5px;
            }
            QComboBox {
                background: #1B2A3D;
                color: #F1F5F9;
                border: 1px solid #50627A;
                border-radius: 5px;
                padding: 5px 8px;
                min-height: 20px;
            }
            QComboBox QAbstractItemView {
                background: #1B2A3D;
                color: #F1F5F9;
                selection-background-color: #2878D0;
                selection-color: white;
            }
            QPushButton {
                background: #2A3B52;
                color: #F8FAFC;
                border: 1px solid #50627A;
                border-radius: 6px;
                padding: 7px 10px;
                min-height: 20px;
                font-weight: bold;
            }
            QPushButton#primary {
                background: #2878D0;
                border-color: #398BE5;
            }
            QPushButton:hover { background: #398BE5; }
            QPushButton:disabled {
                background: #263447;
                color: #8290A3;
                border-color: #34465D;
            }
            QProgressBar {
                background: #26364B;
                border: 1px solid #34465D;
                border-radius: 4px;
            }
            QProgressBar::chunk {
                background: #35C98A;
                border-radius: 3px;
            }
            QSlider::groove:horizontal {
                background: #26364B;
                height: 5px;
                border-radius: 2px;
            }
            QSlider::handle:horizontal {
                background: #3986E8;
                width: 14px;
                margin: -5px 0;
                border-radius: 7px;
            }
        """)

    def _build_modes_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(14)
        heading = QLabel("کنترل حالت‌های دستیار")
        heading.setObjectName("title")
        layout.addWidget(heading)
        description = QLabel(
            "هر قابلیت مستقل از سایر قابلیت‌ها فعال یا غیرفعال می‌شود. "
            "تغییرات بلافاصله در تنظیمات محلی ذخیره می‌شوند."
        )
        description.setObjectName("muted")
        description.setWordWrap(True)
        layout.addWidget(description)
        mode_items = [
            ("text_input", "ورودی متنی", "پذیرش پیام از کادر نوشتاری"),
            ("voice_input", "ورودی صوتی", "دریافت گفتار از میکروفن"),
            ("text_output", "خروجی متنی", "نمایش پاسخ دستیار در پنجره گفتگو"),
            ("voice_output", "خروجی صوتی", "خواندن پاسخ دستیار با صدای مصنوعی"),
        ]
        for key, label, detail in mode_items:
            row = QGroupBox()
            row_layout = QVBoxLayout(row)
            row_layout.setContentsMargins(12, 8, 12, 8)
            checkbox = QCheckBox(label)
            checkbox.setObjectName("modeCheck")
            checkbox.setChecked(self.modes.get(key) if self.modes else False)
            checkbox.setEnabled(self.modes is not None)
            checkbox.toggled.connect(
                lambda checked, mode_key=key: self._on_mode_toggled(mode_key, checked)
            )
            self.mode_checks[key] = checkbox
            detail_label = QLabel(detail)
            detail_label.setObjectName("muted")
            row_layout.addWidget(checkbox)
            row_layout.addWidget(detail_label)
            layout.addWidget(row)
        self.mode_status_label = QLabel("")
        self.mode_status_label.setObjectName("status")
        layout.addWidget(self.mode_status_label)
        layout.addStretch(1)
        self.tabs.addTab(page, "حالت‌های دستیار")
        self._refresh_modes_tab()

    def _on_mode_toggled(self, key, enabled):
        if self.modes is None or self.modes.get(key) == bool(enabled):
            return
        self.modes.set(key, enabled)
        self._refresh_modes_tab()
        if callable(self.on_modes_changed):
            self.on_modes_changed()

    def _refresh_modes_tab(self):
        if self.modes is None:
            self.mode_status_label.setText("تنظیم حالت‌ها در دسترس نیست.")
            return
        for key, checkbox in self.mode_checks.items():
            value = self.modes.get(key)
            if checkbox.isChecked() != value:
                checkbox.blockSignals(True)
                checkbox.setChecked(value)
                checkbox.blockSignals(False)
        enabled_count = sum(self.modes.snapshot().values())
        self.mode_status_label.setText(f"{enabled_count} مورد از ۴ قابلیت فعال است.")

    def _read_config(self):
        if not CONFIG_FILE.exists():
            return {}
        try:
            data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _refresh_devices(self):
        try:
            devices = sd.query_devices()
            input_devices = [
                (i, d) for i, d in enumerate(devices)
                if int(d.get("max_input_channels", 0)) > 0
            ]
            output_devices = [
                (i, d) for i, d in enumerate(devices)
                if int(d.get("max_output_channels", 0)) > 0
            ]

            self.input_combo.clear()
            self.output_combo.clear()

            for index, device in input_devices:
                row = self.input_combo.count()
                self.input_combo.addItem(f"{device['name']}  (#{index})", index)
                hostapis = sd.query_hostapis()
                hostapi_index = int(device.get("hostapi", -1))
                hostapi_name = hostapis[hostapi_index]["name"] if 0 <= hostapi_index < len(hostapis) else None
                self.input_combo.setItemData(row, device["name"], Qt.ItemDataRole.UserRole + 1)
                self.input_combo.setItemData(row, hostapi_name, Qt.ItemDataRole.UserRole + 2)
            for index, device in output_devices:
                row = self.output_combo.count()
                self.output_combo.addItem(f"{device['name']}  (#{index})", index)
                hostapis = sd.query_hostapis()
                hostapi_index = int(device.get("hostapi", -1))
                hostapi_name = hostapis[hostapi_index]["name"] if 0 <= hostapi_index < len(hostapis) else None
                self.output_combo.setItemData(row, device["name"], Qt.ItemDataRole.UserRole + 1)
                self.output_combo.setItemData(row, hostapi_name, Qt.ItemDataRole.UserRole + 2)

            self.input_count_label.setText(f"دستگاه ورودی: {len(input_devices)}")
            self.output_count_label.setText(f"دستگاه خروجی: {len(output_devices)}")

            config = self._read_config()
            self._select_saved_or_default(
                self.input_combo, config.get("input_device"),
                config.get("input_device_name"), config.get("input_hostapi_name"),
                getattr(sd.default, "device", (None, None))[0]
            )
            self._select_saved_or_default(
                self.output_combo, config.get("output_device"),
                config.get("output_device_name"), config.get("output_hostapi_name"),
                getattr(sd.default, "device", (None, None))[1]
            )

            if not input_devices:
                self.input_combo.addItem("هیچ میکروفن ورودی شناسایی نشد", None)
                self.input_combo.setCurrentIndex(0)
            if not output_devices:
                self.output_combo.addItem("هیچ دستگاه خروجی شناسایی نشد", None)
                self.output_combo.setCurrentIndex(0)

            self.status_label.setText(
                f"وضعیت: {len(input_devices)} ورودی و {len(output_devices)} خروجی شناسایی شد."
            )
        except Exception as exc:
            self.status_label.setText(f"خطا در شناسایی دستگاه‌ها: {exc}")

    @staticmethod
    def _select_saved_or_default(combo, saved, saved_name, saved_hostapi, default_device):
        if combo.count() == 0:
            return
        if saved_name:
            for row in range(combo.count()):
                name = combo.itemData(row, Qt.ItemDataRole.UserRole + 1)
                hostapi = combo.itemData(row, Qt.ItemDataRole.UserRole + 2)
                if name == saved_name and (not saved_hostapi or hostapi == saved_hostapi):
                    combo.setCurrentIndex(row)
                    return
        candidates = [saved, default_device]
        for candidate in candidates:
            if candidate is None:
                continue
            for row in range(combo.count()):
                if combo.itemData(row) == candidate:
                    combo.setCurrentIndex(row)
                    return
        combo.setCurrentIndex(0)

    def _selected_device(self, combo, kind):
        value = combo.currentData()
        if value is None:
            raise RuntimeError(f"No {kind} device is available. Check Windows audio settings.")
        return int(value)

    def _gain_changed(self, value):
        self.gain = value / 100.0
        self.gain_label.setText(f"تقویت نرم‌افزاری: {value}٪")

    def _update_level(self):
        displayed = min(100, int(self.level * self.gain * 100))
        self.level_bar.setValue(displayed)
        self.level_label.setText(f"سطح دریافت صدا: {displayed}٪")

    def _start_recording(self):
        if self.recording:
            return
        try:
            device_id = self._selected_device(self.input_combo, "input")
            info = sd.query_devices(device_id)
            self.input_rate = int(info["default_samplerate"])
            self.recorded_chunks = []
            self.recording = True
            self.level = 0.0
            self.recorded_audio = None
            self.play_recording_button.setEnabled(False)
            self.mic_test_button.setEnabled(False)
            self.status_label.setText("وضعیت: در حال ضبط؛ چهار ثانیه صحبت کنید...")

            def callback(indata, frames, time_info, status):
                chunk = indata.copy()
                self.recorded_chunks.append(chunk)
                rms = float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2)))
                self.level = min(1.0, rms)

            self.input_stream = sd.InputStream(
                device=device_id,
                samplerate=self.input_rate,
                channels=1,
                dtype="float32",
                callback=callback
            )
            self.input_stream.start()
            QTimer.singleShot(4000, self._finish_recording)
        except Exception as exc:
            self.recording = False
            self.mic_test_button.setEnabled(True)
            self.status_label.setText(f"خطای میکروفن: {exc}")
            QMessageBox.warning(self, "Microphone error", str(exc))

    def _finish_recording(self):
        try:
            if self.input_stream is not None:
                self.input_stream.stop()
                self.input_stream.close()
                self.input_stream = None
            self.recording = False
            self.mic_test_button.setEnabled(True)

            if not self.recorded_chunks:
                raise RuntimeError("No audio data was captured.")
            self.recorded_audio = np.concatenate(self.recorded_chunks, axis=0)
            self.recorded_rate = self.input_rate
            peak = float(np.max(np.abs(self.recorded_audio)))
            rms = float(np.sqrt(np.mean(self.recorded_audio.astype(np.float64) ** 2)))
            self.play_recording_button.setEnabled(True)
            self.status_label.setText(
                f"ضبط انجام شد؛ Peak: {peak:.3f} | RMS: {rms:.3f} — برای شنیدن صدا، دکمه پخش را بزنید."
            )
        except Exception as exc:
            self.status_label.setText(f"خطا در پایان ضبط: {exc}")

    def _play_test_tone(self):
        try:
            device_id = self._selected_device(self.output_combo, "output")
            info = sd.query_devices(device_id)
            rate = int(info["default_samplerate"])
            channels = min(2, int(info["max_output_channels"]))
            if channels < 1:
                raise RuntimeError("Selected output device has no output channels.")
            t = np.arange(int(rate * 1.2)) / rate
            volume = self.volume_slider.value() / 100.0
            signal = (0.15 * volume) * np.sin(2 * math.pi * 440 * t)
            audio = np.column_stack([signal] * channels).astype(np.float32)
            sd.stop()
            sd.play(audio, samplerate=rate, device=device_id)
            self.status_label.setText("وضعیت: صدای آزمایشی در حال پخش است.")
        except Exception as exc:
            self.status_label.setText(f"خطای خروجی صدا: {exc}")
            QMessageBox.warning(self, "Output error", str(exc))

    def _play_stereo_test(self):
        try:
            device_id = self._selected_device(self.output_combo, "output")
            info = sd.query_devices(device_id)
            if int(info["max_output_channels"]) < 2:
                raise RuntimeError("این دستگاه خروجی از صدای استریو پشتیبانی نمی‌کند.")
            rate = int(info["default_samplerate"])
            volume = self.volume_slider.value() / 100.0
            gap = int(rate * 0.25)
            duration = int(rate * 0.8)
            t = np.arange(duration) / rate
            left = 0.15 * volume * np.sin(2 * math.pi * 440 * t)
            right = 0.15 * volume * np.sin(2 * math.pi * 660 * t)
            silence = np.zeros(gap, dtype=np.float32)
            left_part = np.column_stack([left, np.zeros_like(left)])
            right_part = np.column_stack([np.zeros_like(right), right])
            gap_part = np.zeros((gap, 2), dtype=np.float32)
            audio = np.concatenate([left_part, gap_part, right_part]).astype(np.float32)
            sd.stop()
            sd.play(audio, samplerate=rate, device=device_id)
            self.status_label.setText("وضعیت: ابتدا کانال چپ و سپس کانال راست پخش می‌شود.")
        except Exception as exc:
            self.status_label.setText(f"خطای تست استریو: {exc}")
            QMessageBox.warning(self, "Stereo test", str(exc))

    def _play_recording(self):
        if self.recorded_audio is None:
            return
        try:
            device_id = self._selected_device(self.output_combo, "output")
            output_info = sd.query_devices(device_id)
            output_rate = int(output_info["default_samplerate"])
            audio = self.recorded_audio.copy()
            if self.recorded_rate != output_rate:
                from scipy.signal import resample_poly
                from math import gcd
                divisor = gcd(self.recorded_rate, output_rate)
                audio = resample_poly(
                    audio, output_rate // divisor,
                    self.recorded_rate // divisor, axis=0
                )
            # Gain is applied to this diagnostic playback only.
            audio = np.clip(audio * self.gain, -1.0, 1.0)
            volume = self.volume_slider.value() / 100.0
            audio = np.clip(audio * volume, -1.0, 1.0)
            sd.stop()
            sd.play(audio.astype(np.float32), samplerate=output_rate, device=device_id)
            self.status_label.setText("وضعیت: صدای ضبط‌شده در حال پخش است.")
        except Exception as exc:
            self.status_label.setText(f"خطای پخش ضبط: {exc}")
            QMessageBox.warning(self, "Playback error", str(exc))

    def _save_config(self):
        try:
            input_device = self._selected_device(self.input_combo, "input")
            output_device = self._selected_device(self.output_combo, "output")
            input_info = sd.query_devices(input_device)
            output_info = sd.query_devices(output_device)
            hostapis = sd.query_hostapis()
            input_hostapi = hostapis[int(input_info["hostapi"])]["name"]
            output_hostapi = hostapis[int(output_info["hostapi"])]["name"]
            config = {
                "input_device": input_device,
                "input_device_name": input_info["name"],
                "input_hostapi_name": input_hostapi,
                "output_device": output_device,
                "output_device_name": output_info["name"],
                "output_hostapi_name": output_hostapi,
                "input_gain": self.gain_slider.value(),
                "noise_threshold": self.threshold_slider.value(),
                "output_volume": self.volume_slider.value()
            }
            CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
            CONFIG_FILE.write_text(
                json.dumps(config, indent=2, ensure_ascii=False),
                encoding="utf-8"
            )
            self.status_label.setText("وضعیت: تنظیمات ذخیره شد.")
        except Exception as exc:
            QMessageBox.warning(self, "Save settings", str(exc))

    def _load_config(self):
        config = self._read_config()
        self.gain_slider.setValue(int(config.get("input_gain", 100)))
        self.threshold_slider.setValue(int(config.get("noise_threshold", 5)))
        self.volume_slider.setValue(int(config.get("output_volume", 70)))

    def closeEvent(self, event):
        try:
            if self.input_stream is not None:
                self.input_stream.stop()
                self.input_stream.close()
                self.input_stream = None
            sd.stop()
        except Exception:
            pass
        event.accept()

