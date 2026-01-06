import json
from argparse import ArgumentParser
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import h5py
import keras
import numpy as np
import tensorflow as tf

import config
import runner
from players import rl_utils


def main():
    # Initialize model
    model = rl_utils.initialize_model()

    replay_sink = runner.run_simple(model=model, num_games=10, verbose=True)
    replay_sink.to_hdf5("output/replay_sample.h5")
    return 0

    trained_model = train_model(model)

    # Save trained model
    units = [layer.units for layer in model.layers[:-1]]
    units_str = "x".join(str(u) for u in units)
    ts = datetime.now().strftime(config.TIMESTAMP_FORMAT)
    model_path = Path("models") / f"DQN_{units_str}_{ts}.keras"
    trained_model.save(model_path)
    # save training history for later inspection
    with open(model_path.with_suffix(".json"), 'w') as f:
        json.dump(trained_model.history.history, f, indent=4)

    print(f"Model trained and saved to {model_path}")
    return 0


def train_model(model: keras.Model) -> keras.Model:
    return model


if __name__ == "__main__":
    parser = ArgumentParser()
    args = parser.parse_args()
    main()
