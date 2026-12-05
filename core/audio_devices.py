"""Stable audio-device discovery and identity resolution.

Device indices are not stable across Windows restarts or hot-plug events.
Persist device name + host API identity and resolve the current PortAudio index
each time the application checks or opens a device.
"""
import json
from pathlib import Path

import sounddevice as sd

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


def get_audio_device_status(config=None):
    """Return independent input/output availability and the current device names."""
    try:
        config = read_audio_config() if config is None else config
        devices = list(sd.query_devices())
        hostapis = list(sd.query_hostapis())
        defaults = tuple(sd.default.device)
        result = {}
        for kind in ("input", "output"):
            resolved = resolve_device(kind, config, devices, hostapis, defaults)
            result[kind] = {
                "available": resolved is not None,
                "name": resolved[1].get("name") if resolved else None,
                "index": resolved[0] if resolved else None,
            }
        result["error"] = None
        return result
    except Exception as exc:
        return {
            "input": {"available": False, "name": None, "index": None},
            "output": {"available": False, "name": None, "index": None},
            "error": str(exc),
        }
