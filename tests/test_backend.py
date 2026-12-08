"""
Автотесты backend (запуск:  python -m unittest discover -s tests -v).

ВАЖНО: для проверки логики сайта настоящая нейросеть TensorFlow заменяется
простым "фейковым" классификатором (по ближайшему центру класса), а "цифры"
рисуются программно. Это проверяет код вокруг модели (препроцессинг, API, разбиение,
метрики, фоновый поток, сохранение результатов), но НЕ качество самой CNN.
Качество CNN проверяется только реальным обучением на ваших фотографиях.
"""
import base64
import pickle
import sys
import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend import cnn_model, config, create_app, metrics, preprocessing  # noqa: E402
from backend import trainer as trainer_module  # noqa: E402


def synth_digit(digit, rng, dark_on_light=True):
    """Рисует цифру на 'листе' с шумом и неравномерным освещением."""
    bg, ink = (235, 25) if dark_on_light else (25, 235)
    img = np.full((224, 224, 3), bg, np.float32)
    img += np.linspace(-25, 25, 224, dtype=np.float32)[None, :, None]
    img = np.clip(img, 0, 255).astype(np.uint8)   # putText работает только с uint8
    scale, thick = rng.uniform(4.0, 5.5), int(rng.integers(8, 13))
    (tw, th), _ = cv2.getTextSize(str(digit), cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    org = (int((224 - tw) / 2 + rng.integers(-12, 12)), int((224 + th) / 2 + rng.integers(-12, 12)))
    cv2.putText(img, str(digit), org, cv2.FONT_HERSHEY_SIMPLEX, scale, (ink,) * 3, thick, cv2.LINE_AA)
    rot = cv2.getRotationMatrix2D((112, 112), rng.uniform(-8, 8), 1.0)
    img = cv2.warpAffine(img, rot, (224, 224), borderMode=cv2.BORDER_REPLICATE)
    img = img.astype(np.float32) + rng.normal(0, 5, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def to_data_url(img):
    return "data:image/jpeg;base64," + base64.b64encode(preprocessing.encode_jpeg(img)).decode()


# ---------- фейковая замена TensorFlow ----------
class FakeModel:
    """Классификатор по ближайшему центру класса с интерфейсом, похожим на Keras."""
    def fit(self, x, y, validation_data=None, epochs=1, batch_size=8, callbacks=(), **kw):
        flat = x.reshape(len(x), -1)
        self.centers = np.stack([flat[y == c].mean(axis=0) if (y == c).any() else np.zeros(flat.shape[1])
                                 for c in range(10)])
        for cb in callbacks:
            cb.model = self
        self.stop_training = False
        for epoch in range(epochs):
            for b in range(int(np.ceil(len(x) / batch_size))):
                for cb in callbacks:
                    cb.on_train_batch_end(b, {})
                time.sleep(0.001)
            acc = float((self.predict(x).argmax(1) == y).mean())
            vacc = float((self.predict(validation_data[0]).argmax(1) == validation_data[1]).mean())
            logs = {"accuracy": acc, "val_accuracy": vacc, "loss": 1 - acc, "val_loss": 1 - vacc}
            for cb in callbacks:
                cb.on_epoch_end(epoch, logs)
            if self.stop_training:
                break

    def _probs(self, x):
        d = ((x.reshape(len(x), 1, -1) - self.centers[None]) ** 2).sum(-1)
        e = np.exp(-(d - d.min(1, keepdims=True)) / 2.0)
        return e / e.sum(1, keepdims=True)

    def predict(self, x, verbose=0):
        return self._probs(np.asarray(x))

    __call__ = lambda self, x, training=False: self._probs(np.asarray(x))


class FakeCallback:
    def __init__(self, on_epoch, on_batch, should_stop):
        self.on_epoch, self.on_batch, self.should_stop = on_epoch, on_batch, should_stop

    def on_train_batch_end(self, batch, logs):
        self.on_batch(batch, logs)
        if self.should_stop():
            self.model.stop_training = True

    def on_epoch_end(self, epoch, logs):
        self.on_epoch(epoch, logs)
        if self.should_stop():
            self.model.stop_training = True


def _save(model, path):
    with open(path, "wb") as f:
        pickle.dump(model, f)


def _load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


class BackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        for name, sub in [("DATA_DIR", "data"), ("MODELS_DIR", "models"), ("RESULTS_DIR", "results"), ("LOGS_DIR", "logs")]:
            setattr(config, name, root / sub)
        config.MODEL_PATH = root / "models" / "digit_cnn.fake"
        config.RESULTS_PATH = root / "results" / "training_results.json"
        config.SETTINGS_PATH = root / "results" / "settings.json"
        config.ACTIVITY_PATH = root / "logs" / "activity.jsonl"
        # подменяем TensorFlow-часть
        cnn_model.tf_available = lambda: True
        cnn_model.build_cnn = FakeModel
        cnn_model.make_callback = FakeCallback
        cnn_model.describe_model = lambda m: {"summary": "fake", "params": 0}
        cnn_model.save_model = _save
        cnn_model.load_model = _load
        cls.app = create_app()
        cls.client = cls.app.test_client()
        cls.rng = np.random.default_rng(1)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    # ----- препроцессинг -----
    def test_1_preprocessing(self):
        for dark in (True, False):
            for d in range(10):
                x, info = preprocessing.preprocess(synth_digit(d, self.rng, dark))
                self.assertTrue(info["found"], f"цифра {d} dark={dark} не найдена")
                self.assertEqual(x.shape, (28, 28))
                self.assertTrue(0 <= x.min() and x.max() <= 1.0)
                ys, xs = np.nonzero(x > 0.1)
                self.assertAlmostEqual(xs.mean(), 14, delta=3.0)
                self.assertAlmostEqual(ys.mean(), 14, delta=3.0)
        blank = np.full((224, 224, 3), 200, np.uint8)
        blank = np.clip(blank + self.rng.normal(0, 3, blank.shape), 0, 255).astype(np.uint8)
        self.assertFalse(preprocessing.preprocess(blank)[1]["found"])

    def test_2_same_pipeline_for_file_and_camera(self):
        img = synth_digit(7, self.rng)
        a, _ = preprocessing.preprocess(preprocessing.decode_data_url(to_data_url(img)))
        self.assertEqual(a.shape, (28, 28))

    # ----- метрики -----
    def test_3_metrics(self):
        cm = metrics.confusion_matrix([0, 0, 1, 1, 2, 2], [0, 1, 1, 1, 2, 0], n=3)
        self.assertEqual(cm.tolist(), [[1, 1, 0], [0, 2, 0], [1, 0, 1]])
        rep = metrics.classification_report(cm)
        self.assertAlmostEqual(rep["accuracy"], 4 / 6)
        self.assertAlmostEqual(rep["per_class"][1]["precision"], 2 / 3)
        self.assertAlmostEqual(rep["per_class"][0]["recall"], 0.5)
        y = np.repeat(np.arange(10), 20)
        rest, held = metrics.stratified_split(y, 0.15, np.random.default_rng(0))
        self.assertEqual(len(rest) + len(held), 200)
        self.assertEqual(set(np.bincount(y[held])), {3})

    # ----- API -----
    def test_4_api_empty_state_and_errors(self):
        r = self.client.get("/api/status").get_json()
        self.assertTrue(r["ok"])
        self.assertEqual(r["dataset"]["total"], 0)
        self.assertEqual(r["dataset"]["status"], "empty")
        self.assertFalse(r["model"]["exists"])
        self.assertEqual(self.client.get("/").status_code, 200)
        # обучение на пустом датасете
        r = self.client.post("/api/train/start", json={"epochs": 3, "batch_size": 8, "val_split": 0.2})
        self.assertEqual(r.status_code, 400)
        # распознавание без модели
        r = self.client.post("/api/predict", json={"image": to_data_url(synth_digit(3, self.rng))})
        self.assertEqual(r.status_code, 409)
        self.assertEqual(r.get_json()["code"], "model_missing")
        # плохие запросы
        self.assertEqual(self.client.post("/api/dataset/capture", json={"digit": 11, "image": "x"}).status_code, 400)
        self.assertEqual(self.client.post("/api/dataset/capture", json={"digit": 1, "image": "data:,abc"}).status_code, 400)
        self.assertEqual(self.client.post("/api/dataset/capture", data="not json").status_code, 400)
        # попытки выйти за пределы папки класса должны блокироваться (404 от роутера или 400 от проверки имени)
        for evil in ("..%2F..%2Fapp.py", "..%5C..%5Capp.py", "x.jpg%00.py", "..", "app.py"):
            self.assertIn(self.client.delete(f"/api/dataset/images/1/{evil}").status_code, (400, 404))
            self.assertIn(self.client.get(f"/api/dataset/file/1/{evil}").status_code, (400, 404))
        self.assertTrue((config.BASE_DIR / "app.py").exists())
        self.assertEqual(self.client.delete("/api/dataset/images/1/nofile.jpg").status_code, 400)
        self.assertEqual(self.client.post("/api/train/stop").status_code, 400)
        self.assertEqual(self.client.get("/api/train/results").status_code, 404)
        self.assertEqual(self.client.get("/api/nothing").get_json()["ok"], False)

    def test_5_capture_list_delete(self):
        url = to_data_url(synth_digit(4, self.rng))
        r = self.client.post("/api/dataset/capture", json={"digit": 4, "image": url}).get_json()
        self.assertTrue(r["ok"] and r["count"] == 1)
        name = r["filename"]
        self.assertTrue((config.DATA_DIR / "4" / name).exists())
        lst = self.client.get("/api/dataset/images/4").get_json()
        self.assertEqual(lst["total"], 1)
        self.assertEqual(self.client.get(lst["items"][0]["thumb"]).status_code, 200)
        self.assertEqual(self.client.get(lst["items"][0]["url"]).status_code, 200)
        self.assertEqual(self.client.delete(f"/api/dataset/images/4/{name}").get_json()["count"], 0)

    def test_6_full_training_flow(self):
        n_per_class = 14
        for d in range(10):
            for _ in range(n_per_class):
                url = to_data_url(synth_digit(d, self.rng, dark_on_light=bool(self.rng.integers(0, 2))))
                self.assertTrue(self.client.post("/api/dataset/capture", json={"digit": d, "image": url}).get_json()["ok"])
        st = self.client.get("/api/dataset/stats").get_json()
        self.assertTrue(st["ready"])
        self.assertEqual(st["total"], 10 * n_per_class)
        self.assertEqual(st["counts"], [n_per_class] * 10)

        # неверные параметры
        self.assertEqual(self.client.post("/api/train/start", json={"epochs": 0, "batch_size": 8, "val_split": 0.2}).status_code, 400)
        r = self.client.post("/api/train/start", json={"epochs": 4, "batch_size": 8, "val_split": 0.2})
        self.assertEqual(r.status_code, 200, r.get_json())
        # повторный старт во время обучения -> 409 (если ещё идёт)
        again = self.client.post("/api/train/start", json={"epochs": 4, "batch_size": 8, "val_split": 0.2})
        self.assertIn(again.status_code, (409, 200))
        for _ in range(200):
            s = self.client.get("/api/train/status").get_json()
            if s["status"] not in ("preparing", "running"):
                break
            time.sleep(0.05)
        self.assertEqual(s["status"], "completed", s)
        self.assertEqual(len(s["history"]["loss"]), 4)

        res = self.client.get("/api/train/results").get_json()
        self.assertEqual(res["samples"]["total"], 10 * n_per_class)
        self.assertEqual(res["samples"]["train"] + res["samples"]["val"] + res["samples"]["test"], res["samples"]["total"])
        cm = np.array(res["test"]["confusion_matrix"])
        self.assertEqual(int(cm.sum()), res["samples"]["test"])
        self.assertAlmostEqual(res["test"]["accuracy"], np.trace(cm) / cm.sum())
        print(f"\n   [фейковая модель] test accuracy = {res['test']['accuracy']:.3f}, test samples = {int(cm.sum())}")

        ms = self.client.get("/api/model/status").get_json()
        self.assertTrue(ms["exists"] and ms["loaded"])
        # распознавание новой картинки
        ok_count = 0
        for d in range(10):
            p = self.client.post("/api/predict", json={"image": to_data_url(synth_digit(d, self.rng))}).get_json()
            self.assertTrue(p["found"])
            self.assertAlmostEqual(sum(p["probabilities"]), 1.0, places=4)
            ok_count += p["digit"] == d
        self.assertGreaterEqual(ok_count, 8)
        # пустой кадр
        blank = np.full((224, 224, 3), 210, np.uint8)
        self.assertFalse(self.client.post("/api/predict", json={"image": to_data_url(blank)}).get_json()["found"])

        # статус на Dashboard использует реальные данные
        s = self.client.get("/api/status").get_json()
        self.assertEqual(s["model"]["test_accuracy"], res["test"]["accuracy"])
        self.assertTrue(any(a["kind"] == "training" for a in s["activity"]))

        # перезапуск сайта: новое приложение подхватывает модель и результаты с диска
        from backend.predictor import predictor
        predictor.unload()
        app2 = create_app().test_client()
        self.assertTrue(app2.get("/api/model/status").get_json()["loaded"])
        self.assertTrue(app2.get("/api/train/results").get_json()["ok"])

    def test_7_stop_training(self):
        trainer_module.manager._stop.clear()
        r = self.client.post("/api/train/start", json={"epochs": 200, "batch_size": 4, "val_split": 0.2})
        self.assertEqual(r.status_code, 200, r.get_json())
        time.sleep(0.3)
        self.assertEqual(self.client.post("/api/train/stop").status_code, 200)
        for _ in range(200):
            s = self.client.get("/api/train/status").get_json()
            if s["status"] not in ("preparing", "running"):
                break
            time.sleep(0.05)
        self.assertEqual(s["status"], "stopped")

    def test_7b_import_existing_files(self):
        """Импорт готовых файлов: папки, имена файлов, zip, PNG с прозрачностью, неквадратные и маленькие картинки."""
        import io, zipfile
        from PIL import Image
        from backend import dataset_manager as dm

        def png_bytes(img_bgr, alpha=False):
            im = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
            if alpha:
                im = im.convert("RGBA")
                a = np.where(np.asarray(im.convert("L")) < 128, 255, 0).astype(np.uint8)   # тёмные штрихи непрозрачны
                px = np.asarray(im).copy(); px[..., 3] = a; im = Image.fromarray(px, "RGBA")
            buf = io.BytesIO(); im.save(buf, "PNG"); return buf.getvalue()

        def mnist_like(d):   # белая цифра на чёрном 28x28, как в классических наборах
            img = np.zeros((28, 28, 3), np.uint8)
            cv2.putText(img, str(d), (5, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
            return img

        before = dm.stats()["counts"]
        # 1) разные способы указать цифру
        items = [("digits/3/a.png", png_bytes(synth_digit(3, self.rng))),
                 ("digits/digit_4/b.png", png_bytes(synth_digit(4, self.rng))),
                 ("7_001.png", png_bytes(synth_digit(7, self.rng))),
                 ("5 (2).png", png_bytes(synth_digit(5, self.rng))),
                 ("0.png", png_bytes(mnist_like(0))),                                   # 28x28, белая на чёрном
                 ("1_wide.png", png_bytes(cv2.resize(synth_digit(1, self.rng), (400, 150)))),  # неквадратная
                 ("2_alpha.png", png_bytes(synth_digit(2, self.rng), alpha=True)),      # прозрачный фон
                 ("unknown.png", png_bytes(synth_digit(8, self.rng))),                  # цифру определить нельзя
                 ("notes.txt", b"hello"), ("broken_6.png", b"not an image"), (".DS_Store", b"x")]
        r = dm.import_items(items)
        self.assertEqual(r["imported"], 7, r)
        got = dm.stats()["counts"]
        for d in (0, 1, 2, 3, 4, 5, 7):
            self.assertEqual(got[d] - before[d], 1, f"цифра {d}")
        self.assertEqual(r["skipped_total"], 3)          # unknown.png, notes.txt, broken_6.png
        self.assertEqual(r["ignored"], 1)                # .DS_Store
        # все импортированные картинки должны проходить общий preprocess и находить цифру
        for d in (0, 1, 2, 3, 4, 5, 7):
            newest = dm.list_files(d)[-1]
            x, info = preprocessing.preprocess(preprocessing.read_image_file(newest))
            self.assertTrue(info["found"], f"в импортированной цифре {d} цифра не найдена: {info}")
        # 2) принудительная цифра
        r = dm.import_items([("whatever.png", png_bytes(synth_digit(9, self.rng)))], forced_digit=9)
        self.assertEqual(r["per_class"][9], 1)
        # 3) ZIP с папками, через HTTP-маршрут
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            for d in (6, 8):
                z.writestr(f"set/{d}/x1.png", png_bytes(synth_digit(d, self.rng)))
                z.writestr(f"set/{d}/x2.png", png_bytes(synth_digit(d, self.rng)))
            z.writestr("__MACOSX/set/6/._x1.png", b"junk")
        buf.seek(0)
        res = self.client.post("/api/dataset/import", data={"files": (buf, "digits.zip"), "paths": "digits.zip", "digit": "auto"},
                               content_type="multipart/form-data").get_json()
        self.assertTrue(res["ok"], res)
        self.assertEqual((res["per_class"][6], res["per_class"][8]), (2, 2))
        self.assertEqual(res["stats"]["counts"][6] - before[6], 2)
        # 4) загрузка папкой через HTTP: пути приходят в поле paths
        res = self.client.post("/api/dataset/import", content_type="multipart/form-data", data={
            "files": [(io.BytesIO(png_bytes(synth_digit(1, self.rng))), "a.png")], "paths": ["mydigits/1/a.png"], "digit": "auto"}).get_json()
        self.assertEqual(res["per_class"][1], 1)
        # 5) ошибки
        self.assertEqual(self.client.post("/api/dataset/import", data={}, content_type="multipart/form-data").status_code, 400)
        bad = self.client.post("/api/dataset/import", content_type="multipart/form-data",
                               data={"files": [(io.BytesIO(b"x"), "a.png")], "digit": "11"})
        self.assertEqual(bad.status_code, 400)

    def test_8_settings_and_delete_model(self):
        s = self.client.post("/api/settings", json={"confidence_threshold": 5, "default_epochs": "abc", "smoothing_frames": 3}).get_json()["settings"]
        self.assertEqual(s["confidence_threshold"], 0.99)   # ограничено допустимым максимумом
        self.assertEqual(s["default_epochs"], 30)           # неверное значение проигнорировано
        self.assertEqual(s["smoothing_frames"], 3)
        self.assertEqual(self.client.delete("/api/model").status_code, 200)
        self.assertFalse(self.client.get("/api/model/status").get_json()["exists"])
        self.assertEqual(self.client.get("/api/train/results").status_code, 404)


if __name__ == "__main__":
    unittest.main(verbosity=2)
