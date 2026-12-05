"""Stable audio-device discovery and identity resolution.

Device indices are not stable across Windows restarts or hot-plug events.
Persist device name + host API identity and resolve the current PortAudio index
each time the application checks or opens a device.
"""
import json
from pathlib import Path

import sounddevice as sd
from PySide6.QtMultimedia import QMediaDevices

BASE = Path(__file__).resolve().parent.parent
CONFIG_FILE = BASE / "data" / "settings" / "audio.json"


def read_audio_config():
    try:
        data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def resolve_device(kind, config, devices, hostapis, default_devices):
    """Return (current_index, device_info), or None when the configured device is absent."""
    if kind not in ("input", "output"):
        raise ValueError("kind must be 'input' or 'output'")

    channel_key = "max_input_channels" if kind == "input" else "max_output_channels"
    saved_name = config.get(f"{kind}_device_name")
    saved_hostapi = config.get(f"{kind}_hostapi_name")

    if saved_name:
        for index, device in enumerate(devices):
            if device.get("name") != saved_name:
                continue
            hostapi_index = int(device.get("hostapi", -1))
            hostapi_name = (
                hostapis[hostapi_index].get("name")
                if 0 <= hostapi_index < len(hostapis) else None
            )
            if saved_hostapi and hostapi_name != saved_hostapi:
                continue
            if int(device.get(channel_key, 0)) > 0:
                return index, device
        return None

    saved_index = config.get(f"{kind}_device")
    if saved_index is not None:
        try:
            index = int(saved_index)
        except (TypeError, ValueError):
            return None
        if 0 <= index < len(devices) and int(devices[index].get(channel_key, 0)) > 0:
            return index, devices[index]
        return None

    default_index = default_devices[0 if kind == "input" else 1]
    try:
        index = int(default_index)
    except (TypeError, ValueError):
        index = -1
    if 0 <= index < len(devices) and int(devices[index].get(channel_key, 0)) > 0:
        return index, devices[index]

    for index, device in enumerate(devices):
        if int(device.get(channel_key, 0)) > 0:
            return index, device
    return None


def resolve_audio_device(kind, config=None):
    config = read_audio_config() if config is None else config
    devices = list(sd.query_devices())
    hostapis = list(sd.query_hostapis())
    default_devices = tuple(sd.default.device)
    resolved = resolve_device(kind, config, devices, hostapis, default_devices)
    if resolved is None:
        return None, None
    return resolved


def _normalize_device_name(value):
    """Normalize Windows endpoint descriptions for conservative name matching."""
    return "".join(ch.casefold() for ch in str(value or "") if ch.isalnum())


def _match_qt_device(saved_name, devices):
    if not devices:
        return None
    if not saved_name:
        return devices[0]

    wanted = _normalize_device_name(saved_name)
    if not wanted:
        return None

    exact = [device for device in devices
             if _normalize_device_name(device.description()) == wanted]
    if exact:
        return exact[0]

    partial = [
        device for device in devices
        if wanted in _normalize_device_name(device.description())
        or _normalize_device_name(device.description()) in wanted
    ]
    return partial[0] if len(partial) == 1 else None


def get_audio_device_status(config=None):
    """Read live Windows audio endpoints through Qt, independent of PortAudio's cache."""
    try:
        config = read_audio_config() if config is None else config
        inputs = list(QMediaDevices.audioInputs())
        outputs = list(QMediaDevices.audioOutputs())

        input_device = _match_qt_device(config.get("input_device_name"), inputs)
        output_device = _match_qt_device(config.get("output_device_name"), outputs)

        return {
            "input": {
                "available": input_device is not None,
                "name": input_device.description() if input_device else None,
                "id": bytes(input_device.id()).hex() if input_device else None,
            },
            "output": {
                "available": output_device is not None,
                "name": output_device.description() if output_device else None,
                "id": bytes(output_device.id()).hex() if output_device else None,
            },
            "error": None,
        }
    except Exception as exc:
        return {
            "input": {"available": False, "name": None, "id": None},
            "output": {"available": False, "name": None, "id": None},
            "error": str(exc),
        }


def refresh_portaudio_devices():
    """Reinitialize PortAudio after a hot-plug event; call only when no streams are open."""
    sd._terminate()
    sd._initialize()
    return list(sd.query_devices())
