"""Model-building functions. Each returns a new, untrained Keras model."""
import tensorflow as tf
from tensorflow.keras import layers


def build_mlp():
    """Dense baseline: Flatten -> 512 -> 256 -> 10. No knowledge of image structure."""
    return tf.keras.Sequential([
        tf.keras.Input(shape=(32, 32, 3)),        # declares the input shape, so summary() works now
        layers.Flatten(),                         # (32, 32, 3) -> (3072,)
        layers.Dense(512, activation="relu"),
        layers.Dense(256, activation="relu"),
        layers.Dense(10, activation="softmax"),   # one probability per class
    ], name="mlp_baseline")


def build_cnn(dropout=0.5):
    """Three conv blocks (32 -> 64 -> 128 filters) + a small dense classifier."""
    return tf.keras.Sequential([
        tf.keras.Input(shape=(32, 32, 3)),

        # Block 1: 32 filters on 3x3 RGB patches -> edges, colour blobs
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D((2, 2)),              # 32x32 -> 16x16

        # Block 2: 64 filters combine block-1 features -> textures, corners
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D((2, 2)),              # 16x16 -> 8x8

        # Block 3: 128 filters -> object parts
        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D((2, 2)),              # 8x8 -> 4x4

        # Classifier head
        layers.Flatten(),                         # 4*4*128 = 2048
        layers.Dropout(dropout),                  # active only during training
        layers.Dense(128, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ], name="simple_cnn")