"""Распознавание: загрузка сохранённой модели и предсказание по одному кадру."""
import threading

import numpy as np

from . import cnn_model, config, preprocessing
from .errors import Conflict, Unavailable


class Predictor:
    def __init__(self):
        self._lock = threading.RLock()
        self._model = None
        self._error = None
        self._tried_mtime = None   # чтобы не пытаться бесконечно загружать повреждённый файл

    def _mtime(self):
        try:
            return config.MODEL_PATH.stat().st_mtime
        except OSError:
            return None

    def load(self):
        """Загружает модель с диска. Возвращает True/False, ошибка сохраняется в self._error."""
        with self._lock:
            self._model, self._error = None, None
            mtime = self._mtime()
            self._tried_mtime = mtime
            if mtime is None:
                return False
            try:
                self._model = cnn_model.load_model(config.MODEL_PATH)
                return True
            except Exception as e:  # любая ошибка загрузки не должна ронять сайт
                self._error = f"Ошибка загрузки модели: {e}"
                return False

    reload = load

    def ensure_loaded(self):
        with self._lock:
            mtime = self._mtime()
            if mtime is None:
                self._model, self._error, self._tried_mtime = None, None, None
            elif self._model is None and mtime != self._tried_mtime:
                self.load()

    def unload(self):
        with self._lock:
            self._model, self._error, self._tried_mtime = None, None, None

    def status(self):
        self.ensure_loaded()
        return {"exists": config.MODEL_PATH.exists(), "loaded": self._model is not None,
                "error": self._error, "tf_available": cnn_model.tf_available()}

    def predict(self, img_bgr):
        self.ensure_loaded()
        with self._lock:
            if self._model is None:
                if self._error:
                    raise Unavailable(self._error, code="model_error")
                raise Conflict("Модель ещё не обучена. Перейдите на страницу Model Training.",
                               code="model_missing")
            x, info = preprocessing.preprocess_for_model(img_bgr)
            if not info["found"]:
                return {"found": False, "reason": info["reason"],
                        "preview": preprocessing.preview_data_url(x)}
            probs = np.asarray(self._model(x[np.newaxis, ...], training=False)).reshape(-1)
        digit = int(np.argmax(probs))
        return {"found": True, "digit": digit, "confidence": float(probs[digit]),
                "probabilities": [float(p) for p in probs],
                "preview": preprocessing.preview_data_url(x)}


predictor = Predictor()
