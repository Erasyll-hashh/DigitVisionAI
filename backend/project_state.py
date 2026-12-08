"""Настройки проекта и журнал последних действий (для Dashboard)."""
import json
import threading
from datetime import datetime

from . import config, utils

_lock = threading.Lock()

# (минимум, максимум, тип) для каждой настройки — защита от неверных значений
_LIMITS = {
    "confidence_threshold": (0.30, 0.99, float),
    "smoothing_frames": (1, 15, int),
    "recognition_interval_ms": (100, 2000, int),
    "auto_capture_interval_ms": (300, 5000, int),
    "default_epochs": (1, 200, int),
    "default_batch_size": (4, 256, int),
    "default_val_split": (0.10, 0.40, float),
}


def load_settings():
    settings = dict(config.DEFAULT_SETTINGS)
    try:
        with open(config.SETTINGS_PATH, encoding="utf-8") as f:
            saved = json.load(f)
        settings.update(_clean(saved))
    except (OSError, ValueError):
        pass  # файла нет или он повреждён — берём значения по умолчанию
    return settings


def _clean(data):
    out = {}
    for key, (lo, hi, typ) in _LIMITS.items():
        if key in data:
            try:
                out[key] = max(lo, min(hi, typ(data[key])))
            except (TypeError, ValueError):
                pass
    return out


def save_settings(new_values):
    settings = load_settings()
    settings.update(_clean(new_values))
    utils.atomic_write(config.SETTINGS_PATH, json.dumps(settings, ensure_ascii=False, indent=2))
    return settings


def log_activity(kind, text):
    """Дописывает событие в logs/activity.jsonl. Ошибка записи не должна ломать сайт."""
    try:
        line = json.dumps({"time": datetime.now().astimezone().isoformat(timespec="seconds"),
                           "kind": kind, "text": text}, ensure_ascii=False)
        with _lock:
            config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
            with open(config.ACTIVITY_PATH, "a", encoding="utf-8") as f:
                f.write(line + "\n")
            _trim()
    except OSError:
        pass


def _trim(max_lines=600, keep=300):
    try:
        with open(config.ACTIVITY_PATH, encoding="utf-8") as f:
            lines = f.readlines()
        if len(lines) > max_lines:
            with open(config.ACTIVITY_PATH, "w", encoding="utf-8") as f:
                f.writelines(lines[-keep:])
    except OSError:
        pass


def read_activity(limit=8):
    try:
        with open(config.ACTIVITY_PATH, encoding="utf-8") as f:
            lines = f.readlines()[-limit:]
    except OSError:
        return []
    items = []
    for line in reversed(lines):  # новые сверху
        try:
            items.append(json.loads(line))
        except ValueError:
            continue
    return items
