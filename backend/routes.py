"""HTTP-маршруты: страница сайта и REST API. Логика лежит в других модулях, здесь — только приём запросов."""
import functools
import io
import logging

from flask import Blueprint, jsonify, render_template, request, send_file
from PIL import Image

from . import config, dataset_manager, preprocessing, project_state, trainer
from .errors import AppError, BadRequest, Conflict
from .predictor import predictor

log = logging.getLogger(__name__)
pages = Blueprint("pages", __name__)
api = Blueprint("api", __name__, url_prefix="/api")


def ok(**data):
    return jsonify({"ok": True, **data})


def fail(message, status=400, code=None):
    body = {"ok": False, "error": message}
    if code:
        body["code"] = code
    return jsonify(body), status


def safe(view):
    """Любая ошибка внутри маршрута превращается в понятный JSON-ответ, а не в падение сайта."""
    @functools.wraps(view)
    def wrapper(*args, **kwargs):
        try:
            return view(*args, **kwargs)
        except AppError as e:
            return fail(str(e), e.status, e.code)
        except ValueError as e:
            return fail(str(e), 400)
        except Exception:
            log.exception("Необработанная ошибка в %s", request.path)
            return fail("Внутренняя ошибка сервера. Подробности в logs/app.log", 500)
    return wrapper


def json_body():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise BadRequest("Ожидается JSON в теле запроса")
    return data


@pages.get("/")
def index():
    return render_template("index.html")


# ---------- статус проекта ----------
def _model_info():
    info = predictor.status()
    results = trainer.manager.get_results() if info["exists"] else None
    info["test_accuracy"] = results["test"]["accuracy"] if results else None
    info["trained_at"] = results["trained_at"] if results else None
    return info


@api.get("/status")
@safe
def status():
    return ok(project="DigitVision AI", dataset=dataset_manager.stats(), model=_model_info(),
              training=trainer.manager.get_status(), activity=project_state.read_activity(8))


# ---------- датасет ----------
@api.get("/dataset/stats")
@safe
def dataset_stats():
    return ok(**dataset_manager.stats())


@api.post("/dataset/capture")
@safe
def dataset_capture():
    body = json_body()
    result = dataset_manager.save_image(body.get("digit"), body.get("image"))
    project_state.log_activity("capture", f"Сохранено фото цифры {body.get('digit')} ({result['count']} шт.)")
    return ok(**result)


@api.post("/dataset/import")
@safe
def dataset_import():
    """Загрузка готовых файлов (картинки и/или ZIP). Поля формы: files, paths (путь каждого файла), digit ('auto' или 0..9)."""
    files = request.files.getlist("files")
    if not files:
        raise BadRequest("Не выбраны файлы")
    paths = request.form.getlist("paths")
    digit = request.form.get("digit", "auto")
    forced = None if digit in ("", "auto") else dataset_manager.check_digit(digit)

    def items():
        for i, f in enumerate(files):
            yield (paths[i] if i < len(paths) and paths[i] else (f.filename or "file")), f.read()

    result = dataset_manager.import_items(items(), forced)
    if result["imported"]:
        project_state.log_activity("import", f"Импортировано файлов: {result['imported']}")
    return ok(**result, stats=dataset_manager.stats())


@api.get("/dataset/images/<int:digit>")
@safe
def dataset_images(digit):
    limit = max(1, min(200, request.args.get("limit", 60, type=int)))
    offset = max(0, request.args.get("offset", 0, type=int))
    return ok(**dataset_manager.list_images(digit, limit, offset))


@api.get("/dataset/file/<int:digit>/<filename>")
@safe
def dataset_file(digit, filename):
    """Отдаёт саму картинку (или уменьшенную копию, если ?thumb=1)."""
    path = dataset_manager.image_path(digit, filename)
    if request.args.get("thumb"):
        img = Image.open(path).convert("RGB")
        img.thumbnail((160, 160))
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=80)
        buf.seek(0)
        return send_file(buf, mimetype="image/jpeg", max_age=60)
    return send_file(path, mimetype="image/jpeg", max_age=60)


@api.delete("/dataset/images/<int:digit>/<filename>")
@safe
def dataset_delete(digit, filename):
    result = dataset_manager.delete_image(digit, filename)
    project_state.log_activity("delete", f"Удалено фото цифры {digit}")
    return ok(**result)


# ---------- обучение ----------
@api.post("/train/start")
@safe
def train_start():
    trainer.manager.start(request.get_json(silent=True) or {})
    return ok(message="Обучение запущено")


@api.post("/train/stop")
@safe
def train_stop():
    trainer.manager.stop()
    return ok(message="Останавливаю обучение")


@api.get("/train/status")
@safe
def train_status():
    return ok(**trainer.manager.get_status())


@api.get("/train/results")
@safe
def train_results():
    results = trainer.manager.get_results()
    if results is None:
        return fail("Результатов обучения пока нет", 404, "no_results")
    return ok(**results)


# ---------- распознавание и модель ----------
@api.post("/predict")
@safe
def predict():
    body = json_body()
    try:
        img = preprocessing.decode_data_url(body.get("image"))
    except ValueError as e:
        raise BadRequest(str(e))
    return ok(**predictor.predict(img))


@api.get("/model/status")
@safe
def model_status():
    return ok(**_model_info())


@api.delete("/model")
@safe
def model_delete():
    if trainer.manager.is_active():
        raise Conflict("Нельзя удалять модель во время обучения")
    predictor.unload()
    for path in (config.MODEL_PATH, config.RESULTS_PATH):
        path.unlink(missing_ok=True)
    project_state.log_activity("model", "Модель и результаты обучения удалены")
    return ok(message="Модель удалена")


# ---------- настройки ----------
@api.get("/settings")
@safe
def settings_get():
    return ok(settings=project_state.load_settings())


@api.post("/settings")
@safe
def settings_save():
    saved = project_state.save_settings(json_body())
    project_state.log_activity("settings", "Настройки сохранены")
    return ok(settings=saved)
