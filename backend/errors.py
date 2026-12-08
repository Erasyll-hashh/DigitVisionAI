"""Свои исключения. Каждое знает, какой HTTP-статус вернуть браузеру."""


class AppError(Exception):
    status = 400
    code = None

    def __init__(self, message, code=None):
        super().__init__(message)
        if code:
            self.code = code


class BadRequest(AppError):      # неверные данные от пользователя
    status = 400


class Conflict(AppError):        # например, обучение уже запущено
    status = 409


class Unavailable(AppError):     # например, TensorFlow не установлен
    status = 503


class ServerFailure(AppError):   # ошибка записи файла и т.п.
    status = 500
