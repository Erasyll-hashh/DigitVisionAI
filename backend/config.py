"""Общие настройки проекта: пути к папкам и константы."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"          # data/0 ... data/9 — фотографии цифр
MODELS_DIR = BASE_DIR / "models"      # обученная модель
RESULTS_DIR = BASE_DIR / "results"    # результаты обучения и настройки
LOGS_DIR = BASE_DIR / "logs"          # журнал действий и ошибок

MODEL_PATH = MODELS_DIR / "digit_cnn.keras"
RESULTS_PATH = RESULTS_DIR / "training_results.json"
SETTINGS_PATH = RESULTS_DIR / "settings.json"
ACTIVITY_PATH = LOGS_DIR / "activity.jsonl"

IMG_SIZE = 28                # CNN получает картинки 28x28 (как у классических цифр)
NUM_CLASSES = 10             # цифры 0..9
MIN_PER_CLASS = 10           # меньше этого обучение не запускается
RECOMMENDED_PER_CLASS = 50   # рекомендуемый минимум на класс
TEST_FRACTION = 0.15         # доля тестовой выборки (не участвует в обучении)
TARGET_ACCURACY = 0.80       # целевая точность из задания
MAX_STORED_SIDE = 256        # сохраняем фото не больше 256 px по длинной стороне

# Импорт готовых файлов
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}
MIN_IMPORT_SIDE = 8                  # картинки меньше 8 px считаем мусором
UPSCALE_BELOW = 160                  # маленькие картинки (например 28x28) увеличиваем до 160 px
MAX_ZIP_ENTRIES = 50000
MAX_UNZIPPED_BYTES = 2_000_000_000   # защита от "zip-бомб"
MAX_SINGLE_IMAGE_BYTES = 30_000_000

# Настройки по умолчанию (меняются на странице Settings)
DEFAULT_SETTINGS = {
    "confidence_threshold": 0.70,    # порог уверенности для Live Recognition
    "smoothing_frames": 5,           # сколько кадров усредняем (стабилизация)
    "recognition_interval_ms": 300,  # как часто отправлять кадр на распознавание
    "auto_capture_interval_ms": 1000,
    "default_epochs": 30,
    "default_batch_size": 16,
    "default_val_split": 0.20,
}
