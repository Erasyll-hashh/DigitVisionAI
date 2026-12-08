r"""
Импорт ГОТОВЫХ файлов с цифрами в датасет проекта (data/0 … data/9) — без съёмки на камеру.

Примеры (PowerShell, из папки проекта, при активном .venv):
  python import_dataset.py "C:\Users\Ерасыл\Desktop\digits"            # папка с подпапками 0…9
  python import_dataset.py "C:\Users\Ерасыл\Desktop\digits.zip"        # ZIP-архив с такой же структурой
  python import_dataset.py "D:\sevens" --digit 7                       # все файлы папки — цифра 7
  python import_dataset.py "C:\digits" --clear                         # сначала очистить data/ (спросит подтверждение)

Как определяется цифра (если не указан --digit):
  1) по имени папки:  .../7/img.png, .../digit_7/img.png      2) по имени файла:  7_001.png, 7-a.jpg, 7.png
Форматы: JPG, PNG, BMP, GIF, WEBP, TIFF. Файлы копируются в data/ (исходные не изменяются).
"""
import argparse
import sys
from pathlib import Path

from backend import config, dataset_manager, project_state


def iter_files(root: Path):
    """Отдаёт (путь_для_определения_цифры, байты). В путь входит имя самой выбранной папки."""
    if root.is_file():
        yield root.name, root.read_bytes()
        return
    base = root.parent
    for p in sorted(root.rglob("*")):
        if p.is_file():
            yield str(p.relative_to(base)), p.read_bytes()


def main():
    ap = argparse.ArgumentParser(description="Импорт готовых изображений цифр в датасет DigitVision AI")
    ap.add_argument("source", help="папка с картинками или ZIP-архив")
    ap.add_argument("--digit", type=int, choices=range(10), help="все файлы — эта цифра (иначе определяется автоматически)")
    ap.add_argument("--clear", action="store_true", help="перед импортом удалить все фото из data/")
    args = ap.parse_args()

    src = Path(args.source).expanduser()
    if not src.exists():
        sys.exit(f"Не найдено: {src}")
    dataset_manager.ensure_dirs()

    if args.clear:
        total = sum(dataset_manager.stats()["counts"])
        if input(f"Удалить {total} фото из data/ перед импортом? Введите yes: ").strip().lower() != "yes":
            sys.exit("Отменено.")
        for d in range(config.NUM_CLASSES):
            for f in dataset_manager.list_files(d):
                f.unlink()

    print(f"Импорт из: {src}")
    items = iter_files(src)
    if src.is_file() and src.suffix.lower() == ".zip":
        items = dataset_manager.iter_zip(str(src))
    result = dataset_manager.import_items(items, args.digit)

    print(f"\nИмпортировано: {result['imported']} из {result['files_seen']} найденных изображений")
    print("По цифрам: " + ", ".join(f"{d}: {n}" for d, n in enumerate(result["per_class"])))
    if result["skipped_total"]:
        print(f"\nПропущено: {result['skipped_total']} (показаны первые {len(result['skipped'])})")
        for s in result["skipped"]:
            print(f"  - {s['name']}: {s['reason']}")
        if result["skipped"] and all("определить цифру" in s["reason"] for s in result["skipped"]):
            print("\nСовет: положите файлы в папки 0…9, назовите их как 7_001.png или укажите --digit.")
    if result["imported"]:
        project_state.log_activity("import", f"Импортировано файлов: {result['imported']}")
    st = dataset_manager.stats()
    print(f"\nВ датасете теперь: {st['total']} фото. Статус: {st['status_label']}.")
    for issue in st["issues"]:
        print("  ! " + issue)


if __name__ == "__main__":
    main()
