"""Model-building functions. Each returns a new, untrained Keras model."""
import tensorflow as tf
from tensorflow.keras import layers


def augmentation_layers():
    """Random, label-preserving changes. Active only during training (fit)."""
    return [
        layers.RandomFlip("horizontal"),            # mirror left-right; never upside down
        layers.RandomTranslation(0.1, 0.1),         # shift up to 10% (about 3 px) each way
    ]


def build_mlp():
    """Dense baseline: Flatten -> 512 -> 256 -> 10. No knowledge of image structure."""
    return tf.keras.Sequential([
        tf.keras.Input(shape=(32, 32, 3)),          # declares the input shape, so summary() works now
        layers.Flatten(),                           # (32, 32, 3) -> (3072,)
        layers.Dense(512, activation="relu"),
        layers.Dense(256, activation="relu"),
        layers.Dense(10, activation="softmax"),     # one probability per class
    ], name="mlp_baseline")


def build_cnn(dropout=0.5, augment=False):
    """Three conv blocks (32 -> 64 -> 128 filters) + a small dense classifier."""
    return tf.keras.Sequential([
        tf.keras.Input(shape=(32, 32, 3)),
        *(augmentation_layers() if augment else []),

        # Block 1: 32 filters on 3x3 RGB patches -> edges, colour blobs
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D((2, 2)),                # 32x32 -> 16x16

        # Block 2: 64 filters combine block-1 features -> textures, corners
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D((2, 2)),                # 16x16 -> 8x8

        # Block 3: 128 filters -> object parts
        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D((2, 2)),                # 8x8 -> 4x4

        # Classifier head
        layers.Flatten(),                           # 4*4*128 = 2048
        layers.Dropout(dropout),                    # active only during training
        layers.Dense(128, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ], name="simple_cnn_aug" if augment else "simple_cnn")


def conv_block(x, filters, dropout, weight_decay, batch_norm=True):
    """Two 3x3 convs (each: conv -> BN -> ReLU), then 2x2 max pool and dropout."""
    for _ in range(2):
        x = layers.Conv2D(filters, (3, 3), padding="same",
                          kernel_regularizer=tf.keras.regularizers.l2(weight_decay))(x)
        if batch_norm:
            x = layers.BatchNormalization()(x)      # normalise before the non-linearity
        x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    return layers.Dropout(dropout)(x)


def build_improved_cnn(augment=True, batch_norm=True, weight_decay=1e-4):
    """VGG-style CNN. Flags let you switch features off for ablation runs."""
    inputs = tf.keras.Input(shape=(32, 32, 3))
    x = inputs
    if augment:
        for layer in augmentation_layers():
            x = layer(x)

    x = conv_block(x, 32, 0.2, weight_decay, batch_norm)     # -> 16x16x32
    x = conv_block(x, 64, 0.3, weight_decay, batch_norm)     # -> 8x8x64
    x = conv_block(x, 128, 0.4, weight_decay, batch_norm)    # -> 4x4x128

    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(10, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name="improved_cnn")