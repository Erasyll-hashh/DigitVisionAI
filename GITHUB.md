# Работа с Git и GitHub через VS Code (для начинающих)

> Ничего в этом проекте **не отправлялось в GitHub автоматически**. Все шаги ниже вы делаете сами, когда будете готовы.

## 0. Что такое commit
**Commit** — это «точка сохранения» проекта с коротким описанием. Делайте commit, когда готов **один логичный кусок работы** (например, «добавил сбор данных с камеры»), а не раз в день и не «всё в конце». Так вы сможете откатиться и показать преподавателю историю работы.

## 1. Подготовка (один раз)
1. Установите Git: <https://git-scm.com/download/win> (все настройки по умолчанию).
2. Закройте и заново откройте VS Code. В терминале (`Ctrl+ё`, PowerShell):
   ```powershell
   git --version
   git config --global user.name "Ваше Имя"
   git config --global user.email "почта@от-github.com"
   ```
3. Зарегистрируйтесь на <https://github.com> и создайте **пустой** репозиторий:
   **New repository** → имя `DigitVisionAI` → **без** галочек «Add README», «.gitignore», «license» → Create.
   (Private подойдёт: потом добавите преподавателя в **Settings → Collaborators**, либо сделайте Public, если он просит ссылку.)

## 2. Создайте локальный репозиторий
Откройте папку `DigitVisionAI` в VS Code (**File → Open Folder**), затем в терминале:
```powershell
git init
git branch -M main
```
Слева появится значок **Source Control** (ветка с кружками, `Ctrl+Shift+G`) — там видны все изменения.

## 3. Коммиты по этапам
Проект уже готов целиком, поэтому коммиты делаем **группами файлов** (в этом порядке). Промежуточные коммиты не обязаны запускаться по отдельности — важно, чтобы итоговое состояние проекта работало.

| № | Сообщение commit | Какие файлы добавить |
|---|---|---|
| 1 | `Initial project setup` | `app.py`, `requirements.txt`, `.gitignore`, `backend/__init__.py`, `backend/config.py`, `backend/errors.py`, `backend/utils.py`, `backend/project_state.py`, папки `data`, `models`, `results`, `logs` (в них лежат `.gitkeep`) |
| 2 | `Create dashboard interface` | `templates/index.html`, `static/css/style.css`, `static/js/app.js`, `backend/routes.py` |
| 3 | `Implement camera data collection` | `static/js/camera.js`, `static/js/collection.js`, `backend/preprocessing.py` |
| 4 | `Add dataset management and import` | `backend/dataset_manager.py`, `static/js/dataset.js`, `import_dataset.py` |
| 5 | `Implement CNN model` | `backend/cnn_model.py` |
| 6 | `Add model training` | `backend/trainer.py`, `static/js/training.js` |
| 7 | `Add evaluation metrics` | `backend/metrics.py` |
| 8 | `Implement live recognition` | `backend/predictor.py`, `static/js/recognition.js` |
| 9 | `Add backend tests` | `tests/test_backend.py` |
| 10 | `Update README` | `README.md`, `GITHUB.md` |

Команды для одного коммита (пример — этап 1):
```powershell
git add app.py requirements.txt .gitignore backend/__init__.py backend/config.py backend/errors.py backend/utils.py backend/project_state.py data models results logs
git commit -m "Initial project setup"
```
То же через интерфейс VS Code: в панели Source Control нажмите **+** рядом с нужными файлами → введите сообщение в поле **Message** → **Commit**.

Проверить, что получилось: `git status` (что не закоммичено) и `git log --oneline` (история).

**Коммиты после сбора датасета и обучения** (когда у вас появятся свои данные и результаты):
```powershell
git add data models results
git commit -m "Add collected dataset and trained model"
git add README.md
git commit -m "Add test results to README"
```

## 4. Отправка на GitHub (только когда вы готовы)
```powershell
git remote add origin https://github.com/ВАШ_ЛОГИН/DigitVisionAI.git
git push -u origin main
```
При первом `push` VS Code/Git откроет окно входа в GitHub — войдите через браузер. Дальше после каждого нового commit достаточно `git push` (в VS Code: кнопка **Sync Changes**).

## 5. Что проверить перед сдачей
- На странице репозитория на github.com видны папки `backend`, `static`, `templates`, `tests`, файл `README.md`.
- В `README.md` заполнена таблица «Результаты тестирования» **вашими реальными** цифрами.
- Датасет и модель: по умолчанию они попадают в репозиторий (небольшие). Если не нужны — раскомментируйте строки в конце `.gitignore` **до** первого `git add`. Если файлы уже добавлены: `git rm -r --cached data models`.
- Фото с камеры: убедитесь, что в кадрах нет лиц и личных документов — репозиторий может быть публичным.
- Не загружайте виртуальное окружение `.venv` (оно уже в `.gitignore`).

## 6. Частые проблемы
| Проблема | Решение |
|---|---|
| `git` не найден | Перезапустите VS Code после установки Git |
| `rejected ... fetch first` при push | В репозитории на GitHub что-то уже есть: `git pull --rebase origin main`, затем `git push` |
| Случайно добавили лишний файл | До commit: `git restore --staged имя_файла` |
| Ошибка авторизации | Войдите в GitHub в браузере заново; в VS Code — **Accounts → Sign in with GitHub** |
