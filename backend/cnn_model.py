"""
Архитектура CNN (свёрточной нейросети). Модель создаётся с нуля, без готовых весов.

Вход:  изображение 28x28, 1 канал (после preprocessing.py)
Слои:
  1. Аугментация (только при обучении): небольшой поворот, сдвиг, масштаб.
     Нужна, потому что датасет маленький: сеть видит чуть измененные версии фото
     и меньше "заучивает" конкретные картинки (переобучение).
  2. Conv2D(32, 3x3) + ReLU  -> ищет простые элементы: линии, углы
     MaxPooling 2x2          -> уменьшает картинку вдвое (28 -> 14)
  3. Conv2D(64, 3x3) + ReLU  -> собирает из линий более сложные части цифр
     MaxPooling 2x2          -> 14 -> 7
     Dropout(0.25)           -> случайно "выключает" 25% нейронов — защита от переобучения
  4. Flatten                 -> разворачиваем карты признаков в один вектор
  5. Dense(128) + ReLU       -> "принимает решение" на основе признаков
     Dropout(0.5)
  6. Dense(10) + Softmax     -> вероятности для цифр 0..9 (сумма = 1)

Функции TensorFlow импортируются внутри функций, чтобы сайт открывался,
даже если TensorFlow ещё не установлен (тогда будет понятное сообщение).
"""
import importlib.util
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # меньше лишних сообщений TensorFlow

from .config import IMG_SIZE, NUM_CLASSES


def tf_available():
    return importlib.util.find_spec("tensorflow") is not None


def _keras():
    from tensorflow import keras
    return keras


def build_cnn():
    keras = _keras()
    layers = keras.layers
    model = keras.Sequential([
        layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1)),
        layers.RandomRotation(0.06, fill_mode="constant", fill_value=0.0),
        layers.RandomTranslation(0.08, 0.08, fill_mode="constant", fill_value=0.0),
        layers.RandomZoom(0.1, fill_mode="constant", fill_value=0.0),

        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),

        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(NUM_CLASSES, activation="softmax"),
    ], name="digitvision_cnn")
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def make_callback(on_epoch, on_batch, should_stop):
    """Callback Keras: сообщает о ходе обучения и умеет останавливать его по кнопке Stop."""
    keras = _keras()

    class ProgressCallback(keras.callbacks.Callback):
        def on_train_batch_end(self, batch, logs=None):
            on_batch(batch, logs or {})
            if should_stop():
                self.model.stop_training = True

        def on_epoch_end(self, epoch, logs=None):
            on_epoch(epoch, logs or {})
            if should_stop():
                self.model.stop_training = True

    return ProgressCallback()


def describe_model(model):
    """Текстовое описание архитектуры и число параметров (для страницы Training и README)."""
    lines = []
    try:
        model.summary(print_fn=lambda s, *a, **k: lines.append(str(s)))
        return {"summary": "\n".join(lines), "params": int(model.count_params())}
    except Exception as e:  # описание — не критично, не должно ломать обучение
        return {"summary": f"Не удалось получить описание модели: {e}", "params": 0}


def save_model(model, path):
    """Сохраняем во временный файл и подменяем основной — чтобы не потерять старую модель при сбое."""
    tmp = path.with_name(path.stem + ".tmp.keras")
    model.save(str(tmp))
    os.replace(tmp, path)


def load_model(path):
    return _keras().models.load_model(str(path), compile=False)
