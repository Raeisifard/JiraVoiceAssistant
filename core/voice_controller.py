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
