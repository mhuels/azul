import json
from argparse import ArgumentParser
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import h5py
import keras
import numpy as np
import tensorflow as tf
from tqdm import tqdm

import config
import runner
from players import rl_utils
from players.recording_player import RingBuffer


def main():
    # Initialize model
    model_main = rl_utils.initialize_model()
    model_target = deepcopy(model_main)

    replay_buffer = RingBuffer(max_size=1000)
    sink_curr_run = runner.run_simple(model=model_main, num_games=10, verbose=True)
    for element in sink_curr_run:
        replay_buffer.add(**element)
    batch = replay_buffer.sample_batch(batch_size=64)
    losses = train_model_n_steps(model_main=model_main,
                                 model_target=model_target,
                                 optimizer=keras.optimizers.Adam(learning_rate=1e-3),
                                 n_epochs=10,
                                 **batch)

    np.set_printoptions(precision=3)
    print(f"Losses: {np.array(losses)}")
    print(f"Final loss: {losses[-1]:.3f}")
    runner.run_simple(model=model_main, num_games=10, verbose=True)  # test run with new model

    replay_buffer.to_hdf5("output/replay_buffer.h5")

    # Save trained model
    units = [layer.units for layer in model_main.layers[:-1]]
    units_str = "x".join(str(u) for u in units)
    ts = datetime.now().strftime(config.TIMESTAMP_FORMAT)
    model_path = Path("models") / f"DQN_{units_str}_{ts}.keras"
    model_main.save(model_path)
    # save training history for later inspection
    with open(model_path.with_suffix(".json"), 'w') as f:
        json.dump(losses, f, indent=4)

    print(f"Model trained and saved to {model_path}")
    return 0


def train_model_n_steps(
        model_main: keras.Model,
        model_target: keras.Model,
        s: tf.Tensor,
        a: tf.Tensor,
        R: tf.Tensor,
        s2: tf.Tensor,
        a2_mask: tf.Tensor,
        done: tf.Tensor,
        optimizer: keras.optimizers.Optimizer,
        n_epochs: int = 1,
        gamma: float = 1.,
        show_progress: bool = True,
        **kwargs,  # to ignore extra arguments
) -> list[float]:
    losses: list[float] = []
    for _ in tqdm(range(n_epochs), desc="Training DQN model", disable=not show_progress):
        with tf.GradientTape() as tape:
            q = model_main(s, training=True)  # Q(s,a) for all actions
            q_sa = tf.gather(q, a, axis=1, batch_dims=1)  # Q(s,a) for taken actions
            # single DQN target
            q2 = model_target(s2, training=False)
            q2_masked = tf.where(a2_mask, q2, tf.constant(-1e9, dtype=q2.dtype))
            q2_max = tf.reduce_max(q2_masked, axis=1)
            y = R + (1 - done) * gamma * q2_max
            y = tf.stop_gradient(y)
            loss = tf.keras.losses.Huber()(y, q_sa)
            losses.append(float(loss))
        grads = tape.gradient(loss, model_main.trainable_variables)
        optimizer.apply_gradients(zip(grads, model_main.trainable_variables))
    return losses


if __name__ == "__main__":
    parser = ArgumentParser()
    args = parser.parse_args()
    main()
