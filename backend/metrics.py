"""Метрики качества и разбиение данных. Считаем сами на NumPy — без внешних библиотек."""
import numpy as np


def confusion_matrix(y_true, y_pred, n=10):
    """cm[i][j] — сколько раз настоящая цифра i была распознана как j."""
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def classification_report(cm):
    """Precision, Recall, F1 по каждому классу + усреднения (macro / weighted)."""
    n = cm.shape[0]
    per_class = []
    for i in range(n):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum()) - tp
        fn = int(cm[i, :].sum()) - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append({"digit": i, "precision": precision, "recall": recall,
                          "f1": f1, "support": int(cm[i, :].sum())})
    present = [c for c in per_class if c["support"] > 0]
    total = sum(c["support"] for c in present)

    def macro(key):
        return float(np.mean([c[key] for c in present])) if present else 0.0

    def weighted(key):
        return float(sum(c[key] * c["support"] for c in present) / total) if total else 0.0

    return {"accuracy": float(np.trace(cm) / cm.sum()) if cm.sum() else 0.0,
            "precision": macro("precision"), "recall": macro("recall"), "f1": macro("f1"),
            "weighted": {k: weighted(k) for k in ("precision", "recall", "f1")},
            "per_class": per_class}


def stratified_split(y, fraction, rng):
    """Делит индексы на (остаток, выделенная часть) так, чтобы каждый класс был представлен
    в выделенной части пропорционально (минимум 1 пример на класс)."""
    held = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        k = int(round(len(idx) * fraction))
        k = min(max(k, 1), len(idx) - 1) if len(idx) > 1 else 0
        held.extend(idx[:k].tolist())
    held = np.array(sorted(held), dtype=int)
    rest = np.setdiff1d(np.arange(len(y)), held)
    return rest, held
