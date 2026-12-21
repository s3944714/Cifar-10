"""Plotting, logging and training helpers, reused by every notebook."""
import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf


def plot_history(history, title, save_path=None):
    """Plot training vs validation loss and accuracy side by side."""
    h = history.history
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(h["loss"], label="train")
    ax1.plot(h["val_loss"], label="validation")
    ax1.set(title=f"{title}: loss", xlabel="epoch", ylabel="loss")
    ax1.legend()

    ax2.plot(h["accuracy"], label="train")
    ax2.plot(h["val_accuracy"], label="validation")
    ax2.set(title=f"{title}: accuracy", xlabel="epoch", ylabel="accuracy")
    ax2.legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)   # save BEFORE show, which clears the figure
    plt.show()


def log_experiment(name, model, history, test_acc=None, notes="",
                   path="../results/experiments.csv"):
    """Append one row per training run, so results are never lost."""
    h = history.history
    row = {
        "date": datetime.date.today().isoformat(),
        "model": name,
        "params": model.count_params(),
        "epochs": len(h["loss"]),
        "best_val_acc": round(max(h["val_accuracy"]), 4),
        "test_acc": None if test_acc is None else round(test_acc, 4),
        "notes": notes,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # header only on the first write; mode="a" appends after that
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)
    return row


def shifted_accuracy(model, x, y, shifts=(0, 1, 2, 4, 8)):
    """Accuracy on copies of x shifted right by each number of pixels (width axis)."""
    return {s: model.evaluate(np.roll(x, shift=s, axis=2), y, verbose=0)[1] for s in shifts}


def run_experiment(name, model, x_train, y_train, x_val, y_val,
                   epochs, lr=1e-3, patience=5, batch_size=64, notes="",
                   model_dir="../models", results_dir="../results"):
    """Compile, train, checkpoint, save history and log one run, identically every time.

    `lr` can be a number or a learning-rate schedule. Returns the training History.
    The model in memory ends with its best weights (lowest val_loss), which is also
    the model saved to <model_dir>/<name>.keras.
    """
    model_dir, results_dir = Path(model_dir), Path(results_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    callbacks = [
        # Both callbacks watch val_loss, so they agree on which epoch is "best"
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                         restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(model_dir / f"{name}.keras",
                                           monitor="val_loss", save_best_only=True),
    ]
    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=2,
    )
    pd.DataFrame(history.history).to_csv(results_dir / f"{name}_history.csv", index=False)
    log_experiment(name, model, history, notes=notes, path=results_dir / "experiments.csv")
    return history