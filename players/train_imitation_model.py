import json
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np

import config
from players import rl_utils
from players.custom_imports import keras, tf


def main(data_filename: str, epochs: int = 1):
    # Placeholder filename for training data
    player_type = data_filename.split("-")[1]

    # Initialize model
    model = rl_utils.initialize_model()

    # Load training data
    X, y = load_training_data(data_filename)

    # Train model
    trained_model = train_model(model, X, y, epochs=epochs)

    # Save trained model
    units = [layer.units for layer in model.layers[:-1]]
    units_str = "x".join(str(u) for u in units)
    ts = datetime.now().strftime(config.TIMESTAMP_FORMAT)
    model_path = Path("models") / f"Imitated_{player_type}_{units_str}_epochs={epochs}_{ts}.keras"
    trained_model.save(model_path)
    # save training history for later inspection
    with open(model_path.with_suffix(".json"), 'w') as f:
        json.dump(trained_model.history.history, f, indent=4)

    print(f"Model trained and saved to {model_path}")

    # Example of loading the model
    # loaded_model = keras.models.load_model(filename)
    # print("Model loaded successfully")
    return 0


def load_training_data(filename: str) -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(Path("output") / filename, 'r') as f:
        X = tf.convert_to_tensor(f['X'][:])
        y = tf.convert_to_tensor(f['y'][:])
    return X, y


def train_model(model: keras.Model, X: np.ndarray, y: np.ndarray, epochs: int = 10) -> keras.Model:
    # Assume y is action indices, convert to one-hot for categorical crossentropy
    # num_actions = model.output_shape[1]
    # y_onehot = keras.utils.to_categorical(y, num_classes=num_actions)

    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[keras.metrics.SparseCategoricalAccuracy()],
    )
    model.fit(X, y, epochs=epochs, batch_size=32, validation_split=0.1)
    return model


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("filename", type=str, help="Path to training data file")
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs")
    args = parser.parse_args()
    main(data_filename=args.filename, epochs=args.epochs)
