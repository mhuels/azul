import json
import time
from argparse import ArgumentParser
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from tqdm import tqdm

import config
import runner
from players import rl_utils
from players import visualize as viz
from players.recording_player import RingBuffer
from players.train_utils import measure_time


def main(debug: bool = False, visualize: bool = False) -> int:
    start_time = time.time()
    # Initialize model
    model_main = rl_utils.initialize_model()
    model_target = deepcopy(model_main)

    # parameters
    num_processes = 2
    buffer_size = 10000  # number of decisions
    num_warmup_games = min(100, int(buffer_size / 25))  # 1 game ~ 25 decisions
    approx_num_warmup_decisions = num_warmup_games * 25  # approximate
    num_games_per_round = 10
    batch_size = 1000  # decisions
    assert batch_size <= approx_num_warmup_decisions, "Batch size must be less than or equal to number of warm-up decisions"
    n_epochs_per_round = 10
    learning_rate = 1e-4
    soft_update_factor = 0.01  # set to 1.0 for hard update
    num_training_rounds = 10
    update_target_model_every_n_rounds = 5

    if debug:
        print("Debug mode enabled: reducing training parameters for quick run")
        buffer_size = 2000
        num_warmup_games = 10
        approx_num_warmup_decisions = num_warmup_games * 25
        num_games_per_round = 2
        batch_size = 200
        n_epochs_per_round = 2
        num_training_rounds = 5
        update_target_model_every_n_rounds = 2

    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    replay_buffer = RingBuffer(max_size=buffer_size)

    times: dict[str, float] = {}

    # warm-up replay buffer
    with measure_time(times, "warm-up-play"):
        sink_warmup_run, _ = runner.run_simple_parallel(model=model_main,
                                                        num_games=num_warmup_games,
                                                        num_processes=num_processes,
                                                        verbose=False,
                                                        progress_desc="Warm-up games")
    for element in sink_warmup_run:
        replay_buffer.add(**element)

    # play-train loop
    all_losses: np.ndarray = np.zeros((num_training_rounds, n_epochs_per_round), dtype=np.float32)
    all_avg_scores: np.ndarray = np.zeros((num_training_rounds), dtype=np.float32)
    all_avg_winrates: np.ndarray = np.zeros((num_training_rounds), dtype=np.float32)
    pbar = tqdm(range(num_training_rounds), desc="Training rounds")
    for i in pbar:
        with measure_time(times, "play"):
            sink_curr_run, kpis_curr_run = runner.run_simple_parallel(model=model_main,
                                                                      num_games=num_games_per_round,
                                                                      num_processes=num_processes,
                                                                      verbose=False,
                                                                      show_progress=False)
        all_avg_scores[i] = kpis_curr_run["red_avg_score"]
        all_avg_winrates[i] = kpis_curr_run["red_win_rate"]
        for element in sink_curr_run:
            replay_buffer.add(**element)
        batch = replay_buffer.sample_batch(batch_size=batch_size)
        with measure_time(times, "train"):
            losses = train_model_n_steps(model_main=model_main,
                                         model_target=model_target,
                                         optimizer=optimizer,
                                         n_epochs=n_epochs_per_round,
                                         soft_update_factor=soft_update_factor,
                                         show_progress=False,
                                         **batch)
        all_losses[i, :] = losses
        # Update progress bar with current stats
        pbar.set_description(
            f"Training rounds (score={all_avg_scores[i]:.1f}, winrate={all_avg_winrates[i]:.2f}, loss={losses[-1]:.3f})"
        )
        if (i + 1) % update_target_model_every_n_rounds == 0:
            model_target.set_weights(model_main.get_weights())

    np.set_printoptions(precision=3)
    # print(f"Losses: {all_losses}")
    print(f"Final loss per round: {all_losses[:, -1]}")
    print(f"Average scores per round: {all_avg_scores}")
    print(f"Average winrates per round: {all_avg_winrates}")
    print(f"Final loss (last round): {all_losses[-1, -1]:.3f}")
    print(f"Average score (last round): {all_avg_scores[-1]:.1f}")
    print(f"Average winrate (last round): {all_avg_winrates[-1]:.2f}")
    with measure_time(times, "validation-play"):
        sink_validation_run, kpis_validation_run = runner.run_simple_parallel(model=model_main,
                                                                              num_games=10,
                                                                              num_processes=num_processes,
                                                                              verbose=False)  # test run with new model
    validation_buffer = RingBuffer(max_size=1000)
    for element in sink_validation_run:
        validation_buffer.add(**element)
    validation_loss = float(
        calc_loss(
            model_main=model_main,
            model_target=model_target,
            **validation_buffer.sample_batch(batch_size=validation_buffer.size),
            training=False,
        ))
    print(f"Validation loss: {validation_loss}")
    print(f"Validation average score: {kpis_validation_run['red_avg_score']}")
    print(f"Validation average winrate: {kpis_validation_run['red_win_rate']}")

    # Save replay buffer
    replay_buffer_path = Path("output/replay_buffer.h5")
    replay_buffer.to_hdf5(replay_buffer_path)
    print(f"Replay buffer saved to {replay_buffer_path}")

    # Save trained model
    units = [layer.units for layer in model_main.layers[:-1]]
    units_str = "x".join(str(u) for u in units)
    ts = datetime.now().strftime(config.TIMESTAMP_FORMAT)
    model_path = Path("models") / f"DQN_{units_str}_nrounds={num_training_rounds}_{ts}.keras"
    model_main.save(model_path)
    print(f"Model trained and saved to {model_path}")
    times["total"] = time.time() - start_time
    print("Time spent:")
    for phase, elapsed in times.items():
        print(f"  {phase}: {elapsed:.1f}s")
    # save model and training metadata for later analysis
    json_path = model_path.with_suffix(".json")
    with open(json_path, 'w') as f:
        json.dump(
            {
                "model_parameters": {
                    "num_layers": len(units),
                    "num_units": units,
                },
                "training_parameters": {
                    "buffer_size": buffer_size,
                    "num_warmup_games": num_warmup_games,
                    "approx_num_warmup_decisions": approx_num_warmup_decisions,
                    "num_games_per_round": num_games_per_round,
                    "batch_size": batch_size,
                    "n_epochs_per_round": n_epochs_per_round,
                    "learning_rate": learning_rate,
                    "soft_update_factor": soft_update_factor,
                    "num_training_rounds": num_training_rounds,
                    "update_target_model_every_n_rounds": update_target_model_every_n_rounds,
                },
                "training_history": {
                    "time_spent": times,
                    "validation_loss": validation_loss,
                    "validation_avg_score": kpis_validation_run['red_avg_score'],
                    "validation_avg_winrate": kpis_validation_run['red_win_rate'],
                    "final_loss_per_round": all_losses[:, -1].tolist(),
                    "losses": all_losses.tolist(),
                    "avg_scores": all_avg_scores.tolist(),
                    "avg_winrates": all_avg_winrates.tolist(),
                },
            },
            f,
            indent=4)
    print(f"Training metadata saved to {json_path}")
    # Visualize if requested
    if visualize:
        print("\nVisualizing training history...")
        viz.visualize_training_run(json_path)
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
        soft_update_factor: float = 0.01,  # set to 1.0 for hard update
        show_progress: bool = True,
        **kwargs,  # to ignore extra arguments
) -> np.ndarray:
    losses: np.ndarray = np.zeros((n_epochs, ))
    for i in tqdm(range(n_epochs), desc="Training DQN model", disable=not show_progress):
        with tf.GradientTape() as tape:
            loss = calc_loss(
                model_main=model_main,
                model_target=model_target,
                s=s,
                a=a,
                R=R,
                s2=s2,
                a2_mask=a2_mask,
                done=done,
                gamma=gamma,
                training=True,
            )
            losses[i] = float(loss)
        grads = tape.gradient(loss, model_main.trainable_variables)
        # soft update of main model (smaller updates for stability)
        grads = [g * soft_update_factor if g is not None else None for g in grads]
        optimizer.apply_gradients(zip(grads, model_main.trainable_variables))
    return losses


def calc_loss(
        model_main: keras.Model,
        model_target: keras.Model,
        s: tf.Tensor,
        a: tf.Tensor,
        R: tf.Tensor,
        s2: tf.Tensor,
        a2_mask: tf.Tensor,
        done: tf.Tensor,
        gamma: float = 1.,
        training: bool = False,
        **kwargs,  # to ignore extra arguments
) -> tf.Tensor:
    # Check that a2_mask has at least one valid action per sample where needed
    has_valid_action = tf.reduce_any(a2_mask, axis=1)
    assert tf.reduce_all(
        has_valid_action
        | tf.cast(done, tf.bool)), "Every sample must have at least one valid action in the next state if not done"
    q = model_main(s, training=training)  # Q(s,a) for all actions
    q_sa = tf.gather(q, a, axis=1, batch_dims=1)  # Q(s,a) for taken actions
    # single DQN target
    q2 = model_target(s2, training=False)
    q2_masked = tf.where(a2_mask, q2, tf.constant(-1e9, dtype=q2.dtype))
    q2_max = tf.reduce_max(q2_masked, axis=1)
    y = R + (1 - done) * gamma * q2_max
    y = tf.stop_gradient(y)
    loss = tf.keras.losses.Huber()(y, q_sa)
    return loss


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    parser.add_argument("--visualize",
                        action="store_true",
                        default=False,
                        help="Visualize training history after training completes")
    args = parser.parse_args()
    main(debug=args.debug, visualize=args.visualize)
