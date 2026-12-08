"""Работа с датасетом: сохранение, удаление, статистика и загрузка фото из data/0..9."""
import io
import re
import uuid
import zipfile
from datetime import datetime
from pathlib import PurePosixPath

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import config, preprocessing, utils
from .errors import BadRequest, ServerFailure

FILENAME_RE = re.compile(r"^[A-Za-z0-9_\-]+\.jpg$")  # только безопасные имена файлов


def ensure_dirs():
    for d in range(config.NUM_CLASSES):
        (config.DATA_DIR / str(d)).mkdir(parents=True, exist_ok=True)
    for p in (config.MODELS_DIR, config.RESULTS_DIR, config.LOGS_DIR):
        p.mkdir(parents=True, exist_ok=True)


def check_digit(digit):
    try:
        d = int(digit)
    except (TypeError, ValueError):
        raise BadRequest("Цифра должна быть числом от 0 до 9")
    if not 0 <= d < config.NUM_CLASSES:
        raise BadRequest("Цифра должна быть от 0 до 9")
    return d


def class_dir(d):
    return config.DATA_DIR / str(d)


def list_files(d):
    folder = class_dir(d)
    return sorted(folder.glob("*.jpg")) if folder.exists() else []


def stats():
    """Статистика датасета, считается по реальным папкам при каждом вызове."""
    counts, size = [], 0
    for d in range(config.NUM_CLASSES):
        files = list_files(d)
        counts.append(len(files))
        size += sum(f.stat().st_size for f in files)
    total = sum(counts)

    empty = [d for d, c in enumerate(counts) if c == 0]
    low = [d for d, c in enumerate(counts) if 0 < c < config.MIN_PER_CLASS]
    below_rec = [d for d, c in enumerate(counts) if config.MIN_PER_CLASS <= c < config.RECOMMENDED_PER_CLASS]
    issues = []
    if empty:
        issues.append("Нет изображений для цифр: " + ", ".join(map(str, empty)))
    if low:
        issues.append(f"Меньше {config.MIN_PER_CLASS} изображений для цифр: " + ", ".join(map(str, low)))
    ready = not empty and not low

    if total == 0:
        status, label = "empty", "Пустой"
    elif not ready:
        status, label = "incomplete", "Неполный"
    else:
        status, label = "ready", "Готов к обучению"

    ratio = (min(counts) / max(counts)) if max(counts) else 0.0
    if total == 0:
        balance = "Нет данных"
    elif ratio >= 0.7:
        balance = "Сбалансирован"
    elif ratio >= 0.4:
        balance = "Небольшой дисбаланс"
    else:
        balance = "Сильный дисбаланс"

    return {"counts": counts, "total": total, "classes": config.NUM_CLASSES,
            "size_bytes": size, "status": status, "status_label": label,
            "ready": ready, "issues": issues, "balance": balance,
            "balance_ratio": round(ratio, 3), "below_recommended": below_rec,
            "min_per_class": config.MIN_PER_CLASS,
            "recommended_per_class": config.RECOMMENDED_PER_CLASS}


def _store(d, img):
    """Сохраняет картинку (массив OpenCV) в data/<d>/ под уникальным именем. Возвращает имя файла."""
    h, w = img.shape[:2]
    scale = config.MAX_STORED_SIDE / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    name = f"{d}_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}.jpg"
    try:
        class_dir(d).mkdir(parents=True, exist_ok=True)
        utils.atomic_write(class_dir(d) / name, preprocessing.encode_jpeg(img))
    except (OSError, ValueError) as e:
        raise ServerFailure(f"Не удалось сохранить изображение: {e}")
    return name


def save_image(digit, data_url):
    """Сохраняет кадр из камеры в data/<digit>/."""
    d = check_digit(digit)
    try:
        img = preprocessing.decode_data_url(data_url)
    except ValueError as e:
        raise BadRequest(str(e))
    if min(img.shape[:2]) < 32:
        raise BadRequest("Изображение слишком маленькое")
    name = _store(d, img)
    return {"filename": name, "count": len(list_files(d))}


# ---------- импорт готовых файлов ----------
_KEYWORD_RE = re.compile(r"(?i)(?:digit|class|label|num|цифра|класс)[\s_\-]*(\d)(?!\d)")


def detect_label(rel_path):
    """Определяет цифру по пути к файлу. Порядок проверки:
      1. имя папки: .../7/img.png, .../digit_7/img.png, .../класс 7/img.png
      2. имя файла: '7_001.png', '7-a.jpg', '7 (2).png', 'digit7.png', '7.png'
    Возвращает 0..9 или None, если цифру определить нельзя."""
    parts = [p for p in re.split(r"[\\/]+", str(rel_path)) if p]
    if not parts:
        return None
    for folder in reversed(parts[:-1]):
        folder = folder.strip()
        if re.fullmatch(r"\d", folder):
            return int(folder)
        m = _KEYWORD_RE.fullmatch(folder)
        if m:
            return int(m.group(1))
    stem = parts[-1].rsplit(".", 1)[0]
    m = _KEYWORD_RE.search(stem)
    if m:
        return int(m.group(1))
    tokens = [t for t in re.split(r"[^0-9A-Za-z]+", stem) if t]
    if tokens and len(tokens[0]) == 1 and tokens[0].isdigit():
        return int(tokens[0])
    return None


def _decode_pil(raw):
    """Читает любой распространённый формат (JPG/PNG/BMP/GIF/WEBP/TIFF) в массив BGR.
    Прозрачный фон у PNG заменяется белым, поворот из EXIF учитывается."""
    try:
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw)))
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            bg.alpha_composite(im)
            im = bg
        im = im.convert("RGB")
    except Exception:
        raise ValueError("файл не читается как изображение")
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def _prepare_import(img):
    """Приводит чужую картинку к виду, удобному для общего pipeline: квадрат с полями.
    (Камера всегда даёт квадрат; у готовых файлов бывают любые пропорции и цифра впритык к краю.)"""
    h, w = img.shape[:2]
    if max(h, w) < config.MIN_IMPORT_SIDE:
        raise ValueError("слишком маленькая картинка")
    if max(h, w) < config.UPSCALE_BELOW:   # например, 28x28 — увеличиваем
        k = config.UPSCALE_BELOW / max(h, w)
        img = cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_CUBIC)
        h, w = img.shape[:2]
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    color = np.median(border, axis=0).astype(np.uint8)          # цвет фона = цвет рамки картинки
    side = int(max(h, w) * 1.2)
    canvas = np.empty((side, side, 3), np.uint8)
    canvas[:] = color
    y0, x0 = (side - h) // 2, (side - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = img
    return canvas


def iter_zip(source):
    """Читает ZIP (путь или файловый объект) и отдаёт (путь_внутри_архива, байты). На диск ничего не распаковывается."""
    with zipfile.ZipFile(source) as z:
        infos = [i for i in z.infolist() if not i.is_dir()]
        if len(infos) > config.MAX_ZIP_ENTRIES:
            raise BadRequest(f"В архиве слишком много файлов (больше {config.MAX_ZIP_ENTRIES})")
        if sum(i.file_size for i in infos) > config.MAX_UNZIPPED_BYTES:
            raise BadRequest("Архив слишком большой после распаковки")
        for info in infos:
            if info.file_size > config.MAX_SINGLE_IMAGE_BYTES:
                yield info.filename, None
            else:
                yield info.filename, z.read(info)


def _ignored(name):
    base = PurePosixPath(str(name).replace("\\", "/")).name
    return base.startswith(".") or base.lower() in ("thumbs.db", "desktop.ini") or "__MACOSX" in str(name)


def import_items(items, forced_digit=None):
    """Импортирует файлы в датасет. items — итератор пар (имя_или_путь, байты).
    forced_digit=None — определять цифру автоматически; иначе все файлы идут в этот класс.
    Одна плохая картинка не останавливает импорт — она попадает в список пропущенных."""
    imported, skipped, ignored, seen = [0] * config.NUM_CLASSES, [], 0, 0

    def handle(name, raw):
        nonlocal ignored, seen
        if _ignored(name):
            ignored += 1
            return
        suffix = PurePosixPath(str(name).replace("\\", "/")).suffix.lower()
        if suffix not in config.IMAGE_EXTS:
            skipped.append({"name": str(name), "reason": "не изображение (расширение " + (suffix or "отсутствует") + ")"})
            return
        seen += 1
        try:
            if raw is None or len(raw) > config.MAX_SINGLE_IMAGE_BYTES:
                raise ValueError("файл слишком большой")
            d = forced_digit if forced_digit is not None else detect_label(name)
            if d is None:
                raise ValueError("не удалось определить цифру по названию папки или файла")
            _store(d, _prepare_import(_decode_pil(raw)))
            imported[d] += 1
        except ServerFailure:
            raise
        except ValueError as e:
            skipped.append({"name": str(name), "reason": str(e)})

    for name, raw in items:
        if str(name).lower().endswith(".zip"):
            try:
                for inner, data in iter_zip(io.BytesIO(raw)):
                    handle(inner, data)
            except zipfile.BadZipFile:
                skipped.append({"name": str(name), "reason": "повреждённый ZIP-архив"})
        else:
            handle(name, raw)

    return {"imported": sum(imported), "per_class": imported, "files_seen": seen, "ignored": ignored,
            "skipped_total": len(skipped), "skipped": skipped[:30]}


def list_images(digit, limit=60, offset=0):
    d = check_digit(digit)
    files = list_files(d)[::-1]  # новые сверху (в имени файла есть время)
    items = [{"filename": p.name, "url": f"/api/dataset/file/{d}/{p.name}",
              "thumb": f"/api/dataset/file/{d}/{p.name}?thumb=1",
              "size": p.stat().st_size} for p in files[offset:offset + limit]]
    return {"digit": d, "total": len(files), "offset": offset, "items": items}


def image_path(digit, filename):
    d = check_digit(digit)
    if not FILENAME_RE.match(filename or ""):
        raise BadRequest("Недопустимое имя файла")
    path = class_dir(d) / filename
    if not path.is_file():
        raise BadRequest("Файл не найден")
    return path


def delete_image(digit, filename):
    path = image_path(digit, filename)
    try:
        path.unlink()
    except OSError as e:
        raise ServerFailure(f"Не удалось удалить файл: {e}")
    return {"count": len(list_files(check_digit(digit)))}


def load_dataset():
    """Читает ВСЕ фото, прогоняет через preprocess() и возвращает массивы для обучения.
    Фото, на которых цифра не найдена (пустой кадр), в обучение не попадают."""
    xs, ys, rejected, unreadable = [], [], [], []
    for d in range(config.NUM_CLASSES):
        for path in list_files(d):
            try:
                x, info = preprocessing.preprocess_for_model(preprocessing.read_image_file(path))
            except Exception:
                unreadable.append(path.name)
                continue
            if not info["found"]:
                rejected.append(path.name)
                continue
            xs.append(x)
            ys.append(d)
    if not xs:
        return np.zeros((0, config.IMG_SIZE, config.IMG_SIZE, 1), np.float32), np.zeros(0, int), rejected, unreadable
    return np.stack(xs).astype(np.float32), np.array(ys, dtype=int), rejected, unreadable
