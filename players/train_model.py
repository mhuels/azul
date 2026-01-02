from pathlib import Path

import h5py
import numpy as np
import tensorflow as tf

from players import rl_utils


def load_training_data(filename: str) -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(Path("output") / filename, 'r') as f:
        X = tf.convert_to_tensor(f['X'][:])
        y = tf.convert_to_tensor(f['y'][:])
    return X, y


def train_model(model: tf.keras.Model, X: np.ndarray, y: np.ndarray, epochs: int = 10) -> tf.keras.Model:
    # Assume y is action indices, convert to one-hot for categorical crossentropy
    # num_actions = model.output_shape[1]
    # y_onehot = tf.keras.utils.to_categorical(y, num_classes=num_actions)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy()],
    )
    model.fit(X, y, epochs=epochs, batch_size=32, validation_split=0.1)
    return model


if __name__ == "__main__":
    # Placeholder filename for training data
    data_filename = "decision_data-RecordingPlayer-02-Jan-2026-22-37-51-328658.hdf5"

    # Initialize model
    model = rl_utils.initialize_model()

    # Load training data
    X, y = load_training_data(data_filename)

    # Train model
    epochs = 100
    trained_model = train_model(model, X, y, epochs=epochs)

    # Save trained model
    model_path = Path("models") / f"ImitatedNaive_epochs={epochs}.keras"
    trained_model.save(model_path)

    print(f"Model trained and saved to {model_path}")

    # Example of loading the model
    # loaded_model = tf.keras.models.load_model(filename)
    # print("Model loaded successfully")
