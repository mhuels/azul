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
    model_main = rl_utils.initialize_model()
    model_target = deepcopy(model_main)

    # replay_sink = runner.run_simple(model=model, num_games=4000, verbose=True)
    # replay_sink.to_hdf5("output/replay_sample.h5")

    with h5py.File("output/replay_sample.h5", "r") as f:
        s = np.array(f["s"])
        a = np.array(f["a"])
        a_mask = np.array(f["a_mask"])
        R = np.array(f["R"])
        s2 = np.array(f["s2"])
        a2_mask = np.array(f["a2_mask"])
        done = np.array(f["done"])

    train_model_one_step(model_main=model_main,
                         model_target=model_target,
                         s=s,
                         a=a,
                         a_mask=a_mask,
                         R=R,
                         s2=s2,
                         a2_mask=a2_mask,
                         done=done)

    # Save trained model
    units = [layer.units for layer in model_main.layers[:-1]]
    units_str = "x".join(str(u) for u in units)
    ts = datetime.now().strftime(config.TIMESTAMP_FORMAT)
    model_path = Path("models") / f"DQN_{units_str}_{ts}.keras"
    model_main.save(model_path)
    # save training history for later inspection
    with open(model_path.with_suffix(".json"), 'w') as f:
        json.dump(model_main.history.history, f, indent=4)

    print(f"Model trained and saved to {model_path}")
    return 0


def train_model_one_step(
    model_main: keras.Model,
    model_target: keras.Model,
    s: np.ndarray,
    a: np.ndarray,
    a_mask: np.ndarray,
    R: np.ndarray,
    s2: np.ndarray,
    a2_mask: np.ndarray,
    done: np.ndarray,
    gamma: float = 0.99,  # necessary?
    learning_rate: float = 1e-3,
) -> keras.Model:
    with tf.GradientTape() as tape:
        q = model_main(s)
        q_sa = tf.gather(q, a)  # ?
        # single DQN target
        q2 = model_target(s2)
        q2_masked = tf.where(a2_mask, q2, tf.constant(-1e9, dtype=q2.dtype))
        max_q2 = tf.maximum(q2_masked, axis=1)
        y = R + (1 - done) * gamma * max_q2
        y = tf.stop_gradient(y)

        loss = tf.keras.losses.Huber()(y, q_sa)
    grads = tape.gradient(loss, model_main.trainable_variables)
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    optimizer.apply_gradients(zip(grads, model_main.trainable_variables))
    return model_main


if __name__ == "__main__":
    parser = ArgumentParser()
    args = parser.parse_args()
    main()
