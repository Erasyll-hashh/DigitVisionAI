"""
Обучение модели в фоновом потоке (сайт не зависает).

Порядок:
  1. читаем все фото из data/ и прогоняем через preprocess()
  2. делим на train / validation / test (test = 15%, он НЕ участвует в обучении)
  3. обучаем CNN с нуля
  4. считаем метрики на test-выборке (Accuracy, Precision, Recall, F1, Confusion Matrix)
  5. сохраняем модель в models/ и результаты в results/training_results.json
Все числа — реальные, считаются по данным модели; ничего не подставляется заранее.
"""
import json
import logging
import threading
import time
from datetime import datetime

import numpy as np

from . import cnn_model, config, dataset_manager, metrics, project_state, utils
from .errors import BadRequest, Conflict, Unavailable
from .predictor import predictor

log = logging.getLogger(__name__)
ACTIVE = ("preparing", "running")


class TrainingManager:
    def __init__(self):
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._t0 = None
        self._state = self._fresh_state()

    @staticmethod
    def _fresh_state():
        return {"status": "idle", "message": "Обучение ещё не запускалось", "epoch": 0, "epochs": 0,
                "progress": 0.0, "elapsed": 0.0, "params": None,
                "history": {"accuracy": [], "val_accuracy": [], "loss": [], "val_loss": []}}

    # ---------- управление ----------
    def is_active(self):
        return self._state["status"] in ACTIVE

    def start(self, params):
        params = self._validate(params)
        with self._lock:
            if self.is_active():
                raise Conflict("Обучение уже запущено")
            if not cnn_model.tf_available():
                raise Unavailable("TensorFlow не установлен. Выполните: pip install -r requirements.txt")
            st = dataset_manager.stats()
            if not st["ready"]:
                raise BadRequest("Недостаточно данных для обучения. " + " ".join(st["issues"]))
            self._stop.clear()
            self._t0 = time.monotonic()
            self._state = self._fresh_state()
            self._state.update(status="preparing", message="Загрузка и обработка изображений…",
                               epochs=params["epochs"], params=params)
            self._thread = threading.Thread(target=self._run, args=(params,), daemon=True)
            self._thread.start()
        project_state.log_activity("training", f"Запущено обучение: {params['epochs']} эпох, batch {params['batch_size']}")

    def stop(self):
        with self._lock:
            if not self.is_active():
                raise BadRequest("Обучение сейчас не запущено")
            self._stop.set()
            self._state["message"] = "Останавливаю обучение…"

    @staticmethod
    def _validate(p):
        try:
            params = {"epochs": int(p.get("epochs")), "batch_size": int(p.get("batch_size")),
                      "val_split": float(p.get("val_split"))}
        except (TypeError, ValueError):
            raise BadRequest("Параметры обучения должны быть числами")
        if not 1 <= params["epochs"] <= 200:
            raise BadRequest("Epochs должно быть от 1 до 200")
        if not 4 <= params["batch_size"] <= 256:
            raise BadRequest("Batch Size должен быть от 4 до 256")
        if not 0.1 <= params["val_split"] <= 0.4:
            raise BadRequest("Validation Split должен быть от 0.1 до 0.4")
        return params

    # ---------- состояние ----------
    def _set(self, **kw):
        with self._lock:
            self._state.update(kw)

    def get_status(self):
        with self._lock:
            s = json.loads(json.dumps(self._state))
            if self.is_active() and self._t0:
                s["elapsed"] = time.monotonic() - self._t0
            return s

    @staticmethod
    def get_results():
        try:
            with open(config.RESULTS_PATH, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    # ---------- callbacks Keras ----------
    def _on_epoch(self, epoch, logs):
        with self._lock:
            for key in self._state["history"]:
                self._state["history"][key].append(float(logs.get(key, float("nan"))))
            self._state.update(epoch=epoch + 1, progress=(epoch + 1) / max(1, self._state["epochs"]),
                               elapsed=time.monotonic() - self._t0)

    def _on_batch(self, batch, logs):
        with self._lock:
            steps = self._state.get("steps") or 1
            done = self._state["epoch"] + min(1.0, (batch + 1) / steps)
            self._state["progress"] = min(1.0, done / max(1, self._state["epochs"]))

    # ---------- сам процесс обучения ----------
    def _run(self, params):
        try:
            X, y, rejected, unreadable = dataset_manager.load_dataset()
            per_class = np.bincount(y, minlength=config.NUM_CLASSES) if len(y) else np.zeros(10, int)
            bad = [d for d in range(config.NUM_CLASSES) if per_class[d] < config.MIN_PER_CLASS]
            if bad:
                raise BadRequest(
                    f"После обработки на фото осталось слишком мало цифр для классов: {', '.join(map(str, bad))} "
                    f"(на {len(rejected)} фото цифра не найдена в кадре). Добавьте больше чётких изображений.")

            rng = np.random.default_rng(42)  # фиксированное зерно: разбиение воспроизводимо
            rest, test_idx = metrics.stratified_split(y, config.TEST_FRACTION, rng)
            tr_rel, val_rel = metrics.stratified_split(y[rest], params["val_split"], rng)
            train_idx, val_idx = rest[tr_rel], rest[val_rel]

            counts = np.bincount(y[train_idx], minlength=config.NUM_CLASSES)
            class_weight = {c: float(len(train_idx) / (config.NUM_CLASSES * counts[c]))
                            for c in range(config.NUM_CLASSES) if counts[c] > 0}

            self._set(status="running", message="Идёт обучение…",
                      steps=int(np.ceil(len(train_idx) / params["batch_size"])))
            model = cnn_model.build_cnn()
            callback = cnn_model.make_callback(self._on_epoch, self._on_batch, self._stop.is_set)
            model.fit(X[train_idx], y[train_idx], validation_data=(X[val_idx], y[val_idx]),
                      epochs=params["epochs"], batch_size=params["batch_size"], shuffle=True,
                      class_weight=class_weight, callbacks=[callback], verbose=0)

            if self._stop.is_set():
                self._set(status="stopped", message="Обучение остановлено. Предыдущая модель (если была) не изменена.")
                project_state.log_activity("training", "Обучение остановлено пользователем")
                return

            self._set(message="Оценка на тестовой выборке…")
            probs = np.asarray(model.predict(X[test_idx], verbose=0))
            y_true, y_pred = y[test_idx], probs.argmax(axis=1)
            cm = metrics.confusion_matrix(y_true, y_pred)
            report = metrics.classification_report(cm)
            test_loss = float(-np.mean(np.log(probs[np.arange(len(y_true)), y_true] + 1e-9)))

            cnn_model.save_model(model, config.MODEL_PATH)
            history = self.get_status()["history"]
            results = {
                "trained_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "duration_sec": round(time.monotonic() - self._t0, 1),
                "params": params, "epochs_run": len(history["loss"]),
                "samples": {"train": int(len(train_idx)), "val": int(len(val_idx)), "test": int(len(test_idx)),
                            "total": int(len(y)), "per_class": per_class.tolist(),
                            "rejected_no_digit": len(rejected), "unreadable": len(unreadable)},
                "history": history,
                "test": {"accuracy": report["accuracy"], "loss": test_loss, "precision": report["precision"],
                         "recall": report["recall"], "f1": report["f1"], "weighted": report["weighted"],
                         "confusion_matrix": cm.tolist(), "per_class": report["per_class"]},
                "target": config.TARGET_ACCURACY,
                "meets_target": report["accuracy"] >= config.TARGET_ACCURACY,
                "architecture": cnn_model.describe_model(model),
                "notes": self._notes(report, history, len(test_idx)),
            }
            utils.atomic_write(config.RESULTS_PATH, json.dumps(results, ensure_ascii=False, indent=2))
            predictor.reload()
            acc = report["accuracy"] * 100
            self._set(status="completed", progress=1.0, message=f"Готово. Test Accuracy: {acc:.1f}%")
            project_state.log_activity("training", f"Обучение завершено. Test Accuracy: {acc:.1f}%")
        except BadRequest as e:
            self._set(status="error", message=str(e))
            project_state.log_activity("error", f"Обучение не выполнено: {e}")
        except Exception as e:  # не даём потоку упасть молча
            log.exception("Ошибка обучения")
            self._set(status="error", message=f"Ошибка обучения: {e}")
            project_state.log_activity("error", f"Ошибка обучения: {e}")

    @staticmethod
    def _notes(report, history, n_test):
        """Честные пояснения к результату — вычисляются из реальных метрик."""
        notes = []
        if n_test < 50:
            notes.append(f"Тестовая выборка маленькая ({n_test} фото): метрики статистически нестабильны. "
                         "Чем больше фото, тем надёжнее оценка.")
        if report["accuracy"] < config.TARGET_ACCURACY:
            weak = sorted((c for c in report["per_class"] if c["support"]), key=lambda c: c["recall"])[:3]
            notes.append("Точность ниже цели 80%. Что можно улучшить: (1) собрать больше фото — "
                         "хотя бы 80–100 на цифру; (2) снимать при разном освещении, фоне, "
                         "расстоянии и разными почерками; (3) писать цифры крупно и чётко, "
                         "чтобы они занимали большую часть рамки; (4) увеличить число эпох. "
                         "Хуже всего распознаются цифры: " + ", ".join(str(c["digit"]) for c in weak) + ".")
        if history["accuracy"] and history["val_accuracy"] and \
                history["accuracy"][-1] - history["val_accuracy"][-1] > 0.15:
            notes.append("Training Accuracy заметно выше Validation Accuracy — признак переобучения. "
                         "Помогут новые фото в других условиях.")
        notes.append("Фото из Auto Capture очень похожи друг на друга, а тестовая выборка выбирается случайно "
                     "из тех же снимков, поэтому Test Accuracy может быть завышена. Для честной проверки "
                     "используйте Live Recognition на новых листах и в другое время.")
        return notes


manager = TrainingManager()
