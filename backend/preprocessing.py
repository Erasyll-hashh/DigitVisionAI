"""
Единый pipeline обработки изображений.

ОДНА И ТА ЖЕ функция preprocess() используется:
  - при обучении (для каждого фото из data/),
  - при тестировании,
  - при распознавании с камеры (Live Recognition).
Поэтому модель всегда видит данные, обработанные одинаково.

Шаги:
  1. grayscale (чёрно-белое изображение)
  2. приведение к рабочему размеру 160x160 и лёгкое размытие (убирает шум матрицы камеры)
  3. вычитание фона: морфологически оценивается "чистый фон" (без штрихов) и вычитается
     из картинки -> остаётся только то, что отличается от фона (чернила/маркер). Работает
     при неровном освещении и для тёмной цифры на светлом листе, и для светлой на тёмном.
  4. порог Otsu -> бинарная маска, удаление мелких пятен (шум) и объектов у края кадра
  5. вырезаем цифру по её границам и вписываем в 20x20 с сохранением пропорций
  6. помещаем в холст 28x28 и центрируем по центру масс (цифра всегда "по центру")
  7. нормализация пикселей в диапазон 0..1
"""
import base64

import cv2
import numpy as np

from .config import IMG_SIZE

WORK_SIZE = 160        # рабочий размер для поиска цифры
MIN_CONTRAST = 25      # минимальная "яркость" чернил относительно фона (0..255)
MIN_INK_RATIO = 0.004  # меньше 0.4% площади — считаем, что цифры в кадре нет
MAX_INK_RATIO = 0.50   # больше 50% — в кадре хаос, а не цифра


# ---------- чтение и запись изображений ----------
def decode_bytes(raw):
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Не удалось прочитать изображение")
    return img


def decode_data_url(data_url):
    """Превращает строку 'data:image/jpeg;base64,...' (из браузера) в массив OpenCV."""
    if not isinstance(data_url, str) or "," not in data_url:
        raise ValueError("Некорректный формат изображения")
    if len(data_url) > 12_000_000:
        raise ValueError("Изображение слишком большое")
    try:
        raw = base64.b64decode(data_url.split(",", 1)[1])
    except Exception:
        raise ValueError("Изображение повреждено (не удалось декодировать base64)")
    return decode_bytes(raw)


def read_image_file(path):
    """cv2.imread не умеет читать пути с кириллицей в Windows, поэтому читаем через numpy."""
    return decode_bytes(np.fromfile(str(path), np.uint8).tobytes())


def encode_jpeg(img, quality=90):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("Не удалось закодировать изображение")
    return buf.tobytes()


# ---------- основной pipeline ----------
def preprocess(img_bgr):
    """Возвращает (x, info): x — массив 28x28 float32 в диапазоне 0..1,
    info — словарь: found (найдена ли цифра), reason, ink_ratio."""
    blank = np.zeros((IMG_SIZE, IMG_SIZE), np.float32)
    info = {"found": False, "reason": "no_ink", "ink_ratio": 0.0}

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (WORK_SIZE, WORK_SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    # Оценка фона: "закрытие" стирает тёмные штрихи, "открытие" — светлые (ядро шире любого штриха).
    # Разница между картинкой и фоном = только чернила, при любом освещении и любой толщине линии.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (41, 41))
    dark = cv2.subtract(cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel), gray)   # тёмная цифра на светлом
    light = cv2.subtract(gray, cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel))   # светлая цифра на тёмном
    diff = dark if (dark > MIN_CONTRAST).sum() >= (light > MIN_CONTRAST).sum() else light
    if np.percentile(diff, 99.5) < MIN_CONTRAST:
        return blank, info                            # кадр пустой

    otsu, _ = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (diff > max(otsu, MIN_CONTRAST * 0.6)).astype(np.uint8)

    # убираем мелкие пятна и объекты, прилегающие к краю кадра
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = max(30, int(0.002 * WORK_SIZE * WORK_SIZE))
    comps = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area >= min_area:
            touches = x == 0 or y == 0 or x + w >= WORK_SIZE or y + h >= WORK_SIZE
            comps.append((i, int(area), bool(touches)))
    if not comps:
        return blank, info
    inner = [c for c in comps if not c[2]]
    comps = inner or comps
    largest = max(c[1] for c in comps)
    keep = [c[0] for c in comps if c[1] >= 0.15 * largest]
    clean = np.isin(labels, keep)

    ink_ratio = float(clean.mean())
    info["ink_ratio"] = ink_ratio
    if ink_ratio < MIN_INK_RATIO:
        return blank, info
    if ink_ratio > MAX_INK_RATIO:
        info["reason"] = "too_much"
        return blank, info

    # вырезаем цифру (яркость берём из diff — получаются мягкие края, как у рукописного штриха)
    ink = np.where(clean, diff, 0).astype(np.float32)
    ink /= ink.max()
    ys, xs = np.where(clean)
    crop = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    h, w = crop.shape
    scale = 20.0 / max(h, w)
    crop = cv2.resize(crop, (max(1, round(w * scale)), max(1, round(h * scale))),
                      interpolation=cv2.INTER_AREA)
    canvas = np.zeros((IMG_SIZE, IMG_SIZE), np.float32)
    oy, ox = (IMG_SIZE - crop.shape[0]) // 2, (IMG_SIZE - crop.shape[1]) // 2
    canvas[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop

    # центрируем по центру масс
    m = cv2.moments(canvas)
    if m["m00"] > 0:
        shift = np.float32([[1, 0, IMG_SIZE / 2 - m["m10"] / m["m00"]],
                            [0, 1, IMG_SIZE / 2 - m["m01"] / m["m00"]]])
        canvas = cv2.warpAffine(canvas, shift, (IMG_SIZE, IMG_SIZE))

    info.update(found=True, reason="ok")
    return np.clip(canvas, 0.0, 1.0), info


def preprocess_for_model(img_bgr):
    """То же, но с добавленной осью канала: (28, 28, 1) — формат входа CNN."""
    x, info = preprocess(img_bgr)
    return x[..., np.newaxis], info


def preview_data_url(x28):
    """Картинка 'что видит нейросеть' (увеличенная до 112x112) для показа в браузере."""
    img = cv2.resize((np.squeeze(x28) * 255).astype(np.uint8), (112, 112),
                     interpolation=cv2.INTER_NEAREST)
    ok, buf = cv2.imencode(".png", img)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
