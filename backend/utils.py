"""Мелкие вспомогательные функции."""
import os
import tempfile
from pathlib import Path


def atomic_write(path, data):
    """Безопасная запись файла: сначала во временный файл, затем замена.
    Так при сбое не получится наполовину записанного файла."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    binary = isinstance(data, (bytes, bytearray))
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "wb" if binary else "w", **({} if binary else {"encoding": "utf-8"})) as f:
            f.write(data)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
