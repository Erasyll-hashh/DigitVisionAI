"""Фабрика Flask-приложения DigitVision AI."""
import logging
import os
from logging.handlers import RotatingFileHandler

from flask import Flask, jsonify, request
from werkzeug.exceptions import HTTPException

from . import config, dataset_manager


def create_app():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    dataset_manager.ensure_dirs()

    app = Flask(__name__, template_folder=str(config.BASE_DIR / "templates"),
                static_folder=str(config.BASE_DIR / "static"))
    app.config["MAX_CONTENT_LENGTH"] = 600 * 1024 * 1024  # запрос импорта файлов может быть большим
    app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0           # правки JS/CSS видны сразу
    _setup_logging()

    from .routes import api, pages
    app.register_blueprint(pages)
    app.register_blueprint(api)

    @app.errorhandler(Exception)
    def on_error(e):
        is_api = request.path.startswith("/api/")
        if isinstance(e, HTTPException):
            if is_api:
                msg = {404: "Маршрут API не найден", 405: "Метод не поддерживается", 413: "Слишком большой запрос"}.get(e.code, e.description)
                return jsonify(ok=False, error=msg), e.code
            return e
        logging.getLogger(__name__).exception("Необработанная ошибка")
        if is_api:
            return jsonify(ok=False, error="Внутренняя ошибка сервера. Подробности в logs/app.log"), 500
        return "Внутренняя ошибка сервера", 500

    return app


def _setup_logging():
    root = logging.getLogger()
    if any(getattr(h, "_digitvision", False) for h in root.handlers):
        return
    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    handlers = [logging.StreamHandler()]
    try:
        handlers.append(RotatingFileHandler(config.LOGS_DIR / "app.log", maxBytes=1_000_000,
                                            backupCount=2, encoding="utf-8"))
    except OSError:
        pass
    for h in handlers:
        h.setFormatter(fmt)
        h._digitvision = True
        root.addHandler(h)
