"""Seeds, class weights, callbacks and the two-stage training loop."""

import os
import random
from pathlib import Path

import keras
import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight

from src.config import NUM_CLASSES, SEED


def set_seed(seed=SEED):
    """Fix the Python, NumPy and TensorFlow random seeds.

    Runs on a GPU can still differ slightly between sessions because some
    cuDNN kernels are not deterministic, but splits, shuffling order and
    augmentation draws start from the same state.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)


def class_weights(train_labels, num_classes=NUM_CLASSES):
    """'Balanced' class weights n_samples / (n_classes * n_samples_in_class).

    A training image of a rare class (Cigar Shaped, ~1.9 % of the data) then
    counts several times more in the loss than one of a frequent class, so the
    model cannot ignore rare classes to get a higher accuracy.
    """
    classes = np.arange(num_classes)
    weights = compute_class_weight("balanced", classes=classes, y=train_labels)
    return {int(c): float(w) for c, w in zip(classes, weights)}


def compile_model(model, learning_rate):
    """Adam + categorical cross-entropy, tracking accuracy and macro-F1."""
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.F1Score(average="macro", name="f1_macro"),
        ],
    )


class LearningRateLogger(keras.callbacks.Callback):
    """Adds the current learning rate to the epoch logs (saved by CSVLogger)."""

    def on_epoch_end(self, epoch, logs=None):
        if logs is not None:
            logs["lr"] = float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))


def stage_paths(ckpt_dir, arch, stage):
    """File names used for one training stage inside the checkpoint folder."""
    ckpt_dir = Path(ckpt_dir)
    prefix = f"{arch}_stage{stage}"
    return {
        "best": ckpt_dir / f"{prefix}_best.weights.h5",
        "final": ckpt_dir / f"{prefix}_final.weights.h5",
        "log": ckpt_dir / f"{prefix}_log.csv",
        "backup": ckpt_dir / f"{prefix}_backup",
    }


def read_log(path):
    """Read a CSVLogger file; after a resumed run keep the last row per epoch."""
    log = pd.read_csv(path)
    return log.drop_duplicates("epoch", keep="last").reset_index(drop=True)


def train_stage(model, train_ds, val_ds, *, arch, stage, ckpt_dir, epochs,
                initial_epoch=0, class_weight=None, patience=4,
                lr_patience=2, min_lr=1e-7):
    """Train one stage with checkpoints that survive a Colab disconnect.

    The model must already be compiled. Callbacks:
    - EarlyStopping on val_loss with restore_best_weights=True;
    - ReduceLROnPlateau: halve the learning rate when val_loss stalls;
    - ModelCheckpoint: best weights by val_loss, saved to Google Drive;
    - BackupAndRestore: state after every epoch, so a re-run after a
      disconnect continues from the last finished epoch;
    - CSVLogger: per-epoch metrics, also used to plot the curves.

    Only the validation set is used to pick the epoch; the test set is never
    passed here. If the stage already finished in an earlier session (final
    weights exist), the weights are loaded and training is skipped.
    Returns the per-epoch log as a DataFrame.
    """
    paths = stage_paths(ckpt_dir, arch, stage)
    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)

    if paths["final"].exists() and paths["log"].exists():
        print(f"Stage {stage} already finished, loading {paths['final'].name}")
        model.load_weights(paths["final"])
        return read_log(paths["log"])

    # After a disconnect the checkpoint must only be overwritten by an epoch
    # that beats the best val_loss seen before the disconnect.
    best_so_far = None
    if paths["log"].exists():
        previous = read_log(paths["log"])
        if len(previous):
            best_so_far = float(previous["val_loss"].min())

    callbacks = [
        LearningRateLogger(),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=lr_patience, min_lr=min_lr, verbose=1),
        keras.callbacks.ModelCheckpoint(
            paths["best"], monitor="val_loss", save_best_only=True,
            save_weights_only=True, initial_value_threshold=best_so_far, verbose=1),
        keras.callbacks.BackupAndRestore(str(paths["backup"])),
        keras.callbacks.CSVLogger(str(paths["log"]), append=True),
    ]
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        initial_epoch=initial_epoch,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=2,
    )

    # EarlyStopping restores the best epoch only within this session; the
    # checkpoint file holds the best epoch over all sessions, so load it.
    model.load_weights(paths["best"])
    model.save_weights(paths["final"])
    return read_log(paths["log"])
