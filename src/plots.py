"""Figures for the data notebook and the model reports (saved to reports/figures)."""

import matplotlib.pyplot as plt
import numpy as np

from src.config import NUM_CLASSES, SHORT_NAMES


def _save(fig, path):
    """Charts go to PNG; grids of galaxy photos go to JPEG, which is ~10x smaller for them."""
    if path is None:
        return
    if str(path).lower().endswith(".jpg"):
        fig.savefig(path, dpi=110, bbox_inches="tight", pil_kwargs={"quality": 90})
    else:
        fig.savefig(path, dpi=150, bbox_inches="tight")


def plot_class_distribution(labels_by_split, path=None):
    """Grouped bar chart of images per class for each split (e.g. train/val/test)."""
    names = list(labels_by_split)
    counts = {name: np.bincount(y, minlength=NUM_CLASSES) for name, y in labels_by_split.items()}
    x = np.arange(NUM_CLASSES)
    width = 0.8 / len(names)

    fig, ax = plt.subplots(figsize=(12, 5))
    for k, name in enumerate(names):
        bars = ax.bar(x + (k - (len(names) - 1) / 2) * width, counts[name], width,
                      label=f"{name} ({counts[name].sum():,})")
        ax.bar_label(bars, fontsize=7, padding=1)
    ax.set_xticks(x, SHORT_NAMES, rotation=30, ha="right")
    ax.set_ylabel("Images")
    ax.set_title("Images per class in each split")
    ax.legend()
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_examples_grid(images, labels, per_class=5, seed=0, path=None):
    """A grid with `per_class` random images of every class, one class per row."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(NUM_CLASSES, per_class,
                             figsize=(per_class * 1.9, NUM_CLASSES * 2.0))
    for c in range(NUM_CLASSES):
        chosen = rng.choice(np.flatnonzero(labels == c), per_class, replace=False)
        for k, idx in enumerate(chosen):
            ax = axes[c, k]
            ax.imshow(images[idx])
            ax.set_xticks([])
            ax.set_yticks([])
            if k == 0:
                ax.set_ylabel(f"{c}: {SHORT_NAMES[c]}", fontsize=9)
    fig.suptitle("Galaxy10 DECaLS: random examples per class", y=1.0)
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_history(log, stage_boundary=None, title="", path=None):
    """Accuracy, loss and learning rate per epoch over both training stages.

    `log` is the concatenated CSVLogger table (columns accuracy, val_accuracy,
    loss, val_loss, learning_rate). A dotted line marks where fine-tuning started and a
    star the epoch with the lowest validation loss (the one that was kept).
    """
    epochs = log["epoch"].to_numpy() + 1
    best = int(np.argmin(log["val_loss"].to_numpy()))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, metric in zip(axes[:2], ("accuracy", "loss")):
        ax.plot(epochs, log[metric], label=f"train {metric}")
        ax.plot(epochs, log[f"val_{metric}"], label=f"val {metric}")
        ax.plot(epochs[best], log[f"val_{metric}"].iloc[best], "k*", markersize=12,
                label=f"best epoch ({epochs[best]})")
        ax.set_xlabel("Epoch")
        ax.set_title(metric.capitalize())
    axes[2].plot(epochs, log["learning_rate"], color="tab:green")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("Epoch")
    axes[2].set_title("Learning rate")
    for ax in axes:
        if stage_boundary is not None:
            ax.axvline(stage_boundary + 0.5, color="gray", linestyle=":",
                       label="start of fine-tuning")
        ax.grid(alpha=0.3)
    axes[0].legend()
    axes[1].legend()
    fig.suptitle(title)
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_confusion_matrix(cm, normalize=False, title="", path=None):
    """Confusion matrix heat map; rows are true classes, columns predictions.

    With normalize=True each row is divided by its sum, so the diagonal shows
    the recall of each class and rare classes are as readable as big ones.
    """
    cm = np.asarray(cm, dtype=np.float64)
    values = cm / cm.sum(axis=1, keepdims=True) if normalize else cm

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(values, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    fig.colorbar(im, ax=ax, fraction=0.046)
    threshold = values.max() / 2
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            text = f"{values[i, j]:.2f}" if normalize else f"{int(values[i, j])}"
            ax.text(j, i, text, ha="center", va="center", fontsize=8,
                    color="white" if values[i, j] > threshold else "black")
    ax.set_xticks(range(NUM_CLASSES), SHORT_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(NUM_CLASSES), SHORT_NAMES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_confusion_examples(images, y_true, y_pred, probs, pairs, per_pair=5,
                            seed=0, path=None):
    """For each (true, pred, count) pair show up to `per_pair` test images with that error.

    `images` holds the test images in the same order as y_true / y_pred.
    """
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(len(pairs), per_pair,
                             figsize=(per_pair * 2.2, len(pairs) * 2.5), squeeze=False)
    for row, (t, p, count) in enumerate(pairs):
        idx = np.flatnonzero((y_true == t) & (y_pred == p))
        chosen = rng.choice(idx, min(per_pair, len(idx)), replace=False)
        for k in range(per_pair):
            ax = axes[row, k]
            ax.axis("off")
            if k < len(chosen):
                ax.imshow(images[chosen[k]])
                ax.set_title(f"p={probs[chosen[k], p]:.2f}", fontsize=8)
        axes[row, 0].text(-0.08, 0.5, f"{SHORT_NAMES[t]}\n-> {SHORT_NAMES[p]}\n({count} errors)",
                          transform=axes[row, 0].transAxes, ha="right", va="center", fontsize=9)
    fig.suptitle("Most frequent confusions (true -> predicted, p = predicted probability)")
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_confident_errors(images, y_true, y_pred, probs, n=10, path=None):
    """The n wrong test predictions with the highest predicted probability."""
    wrong = np.flatnonzero(y_true != y_pred)
    conf = probs[wrong, y_pred[wrong]]
    chosen = wrong[np.argsort(conf)[::-1][:n]]

    cols = 5
    rows = int(np.ceil(len(chosen) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 3.0), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, idx in zip(axes.ravel(), chosen):
        ax.imshow(images[idx])
        ax.set_title(f"true: {SHORT_NAMES[y_true[idx]]}\npred: {SHORT_NAMES[y_pred[idx]]} "
                     f"({probs[idx, y_pred[idx]]:.2f})", fontsize=8, color="darkred")
    fig.suptitle("Most confident errors on the test set")
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_augmentation(augment, image, n=5, seed=0, path=None):
    """One original image and n random augmented versions of it."""
    import tensorflow as tf

    tf.random.set_seed(seed)
    batch = tf.convert_to_tensor(np.repeat(image[None].astype("float32"), n, axis=0))
    augmented = augment(batch, training=True).numpy()
    fig, axes = plt.subplots(1, n + 1, figsize=((n + 1) * 2.2, 2.6))
    axes[0].imshow(image)
    axes[0].set_title("original")
    for k in range(n):
        axes[k + 1].imshow(np.clip(augmented[k], 0, 255).astype("uint8"))
        axes[k + 1].set_title(f"augmented {k + 1}")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    _save(fig, path)
    return fig

