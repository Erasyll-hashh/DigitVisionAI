"""Точка входа. Запуск:  python app.py   ->  http://127.0.0.1:5000"""
from backend import create_app

app = create_app()

if __name__ == "__main__":
    # debug=False: автоперезапуск Flask конфликтует с обучением TensorFlow в фоновом потоке.
    # После правки Python-кода просто остановите сервер (Ctrl+C) и запустите заново.
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
