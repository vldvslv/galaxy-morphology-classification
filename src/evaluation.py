"""Test-set metrics: accuracy, macro-F1, per-class report and the most frequent confusions."""

import json
import time

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src.config import CLASS_NAMES, NUM_CLASSES


def predict_dataset(model, dataset):
    """Run the model over a tf.data dataset; return (probabilities, true labels).

    The dataset must not be shuffled, so the order matches the index array
    it was built from.
    """
    probs, y_true = [], []
    for x, y in dataset:
        probs.append(model(x, training=False).numpy())
        y_true.append(np.argmax(y.numpy(), axis=1))
    return np.concatenate(probs), np.concatenate(y_true)


def compute_metrics(y_true, y_pred):
    """Accuracy, macro-F1, weighted-F1, the per-class report and the confusion matrix.

    Macro-F1 is the plain average of the ten per-class F1 scores, so the rare
    Cigar Shaped class counts as much as the frequent Round Smooth class.
    Accuracy alone would mostly reflect the big classes.
    """
    labels = np.arange(NUM_CLASSES)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", labels=labels)),
        "report": classification_report(
            y_true, y_pred, labels=labels, target_names=CLASS_NAMES,
            digits=4, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def report_text(y_true, y_pred):
    """The classification report as printable text."""
    return classification_report(
        y_true, y_pred, labels=np.arange(NUM_CLASSES), target_names=CLASS_NAMES,
        digits=4, zero_division=0)


def top_confusions(cm, k=5):
    """The k most frequent (true class, predicted class, count) off-diagonal cells."""
    cm = np.asarray(cm)
    pairs = [(t, p, int(cm[t, p]))
             for t in range(cm.shape[0]) for p in range(cm.shape[1]) if t != p]
    pairs.sort(key=lambda item: item[2], reverse=True)
    return pairs[:k]


def save_metrics(path, metrics, extra=None):
    """Write metrics (and any extra fields) to a JSON file."""
    data = {**metrics, **(extra or {})}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def time_single_prediction(model, image, repeats=30, warmup=5):
    """Median time in milliseconds to predict one image (batch of 1).

    `image` is one HxWx3 array. Warm-up calls are excluded because the first
    calls include graph tracing and memory allocation.
    """
    batch = np.expand_dims(np.asarray(image, dtype=np.float32), 0)
    for _ in range(warmup):
        model(batch, training=False)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model(batch, training=False)
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))
