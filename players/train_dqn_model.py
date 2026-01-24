import json
import os
import signal
import time
from argparse import ArgumentParser
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
from tqdm import tqdm

import config
from players import rl_utils
from players import visualize as viz
from players.custom_imports import keras, tf
from players.parallel_play import ParallelGameRunner
from players.recording_player import RingBuffer
from players.train_utils import measure_time

# Global flag for interruption
_interrupt_requested = False


def _signal_handler(signum, frame):
    """Handle interrupt signals."""
    global _interrupt_requested
    _interrupt_requested = True


def main(debug: bool = False, visualize: bool = False, init_model_path: Path | None = None) -> int:
    global _interrupt_requested
    signal.signal(signal.SIGINT, _signal_handler)  # handle Ctrl+C manually

    start_time = time.time()

    # Initialize model
    model_main = rl_utils.initialize_model()
    if init_model_path is not None:
        load_model_weights(model_main, init_model_path)

    model_target = deepcopy(model_main)
    model_best = deepcopy(model_main)

    # parameters
    max_num_processes: int | None = None  # use all available CPUs
    buffer_size = 10000  # number of decisions
    num_warmup_games = min(100, int(buffer_size / 25))  # 1 game ~ 25 decisions
    approx_num_warmup_decisions = num_warmup_games * 25  # approximate
    num_games_per_round = 10
    batch_size = 1000  # decisions
    assert (batch_size
            <= approx_num_warmup_decisions), "Batch size must be less than or equal to number of warm-up decisions"
    n_epochs_per_round = 10
    learning_rate = 1e-4
    soft_update_factor = 0.01  # set to 1.0 for hard update
    epsilon = 0.01  # for epsilon-greedy policy in workers, choose 0.0 for greedy
    reward_method = "delayed"  # "immediate" or "delayed"
    num_training_rounds = 100
    update_target_model_every_n_rounds = 5
    num_validation_games = 100

    # determine number of processes to use
    if max_num_processes is None:
        max_num_processes = os.cpu_count() or 1
    num_processes = min(num_games_per_round, max_num_processes)
    print(f"Using {num_processes} parallel processes for game playing")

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

    pgr = ParallelGameRunner(model_main, num_processes=num_processes, reward_method=reward_method)

    # warm-up replay buffer
    with measure_time(times, "warm-up-play"):
        sink_warmup_run, _ = pgr.run_games(num_games=num_warmup_games, progress_desc="Warmup games")
    for element in sink_warmup_run:
        replay_buffer.add(**element)

    # play-train loop
    all_losses: np.ndarray = np.zeros((num_training_rounds, n_epochs_per_round), dtype=np.float32)
    all_avg_scores: np.ndarray = np.zeros((num_training_rounds), dtype=np.float32)
    all_avg_winrates: np.ndarray = np.zeros((num_training_rounds), dtype=np.float32)
    all_avg_sum_of_rewards: np.ndarray = np.zeros((num_training_rounds), dtype=np.float32)
    all_avg_q_chosen: np.ndarray = np.zeros((num_training_rounds), dtype=np.float32)
    pbar = tqdm(range(num_training_rounds), desc="Training rounds")
    best_round: int = -1
    completed_rounds: int = 0

    for i in pbar:
        if _interrupt_requested:
            break

        # play part
        with measure_time(times, "play"):
            pgr.set_weights(model_main)  # push latest policy to workers
            sink_curr_run, kpis_curr_run = pgr.run_games(num_games=num_games_per_round,
                                                         show_progress=False,
                                                         epsilon=epsilon)
        all_avg_scores[i] = kpis_curr_run["red_avg_score"]
        all_avg_winrates[i] = kpis_curr_run["red_win_rate"]
        all_avg_sum_of_rewards[i] = kpis_curr_run["red_avg_sum_of_rewards"]
        all_avg_q_chosen[i] = kpis_curr_run["red_avg_q_chosen"]
        for element in sink_curr_run:
            replay_buffer.add(**element)
        if i > 0 and all_avg_scores[i] > all_avg_scores[:i].max():
            model_best.set_weights(model_main.get_weights())
            best_round = i

        # train part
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
            f"Training rounds (score={all_avg_scores[i]:.1f}, "
            f"winrate={all_avg_winrates[i]:.2f}, return={all_avg_sum_of_rewards[i]:.2f}, Q={all_avg_q_chosen[i]:.2f}, loss={losses[-1]:.3f})"
        )
        if (i + 1) % update_target_model_every_n_rounds == 0:
            model_target.set_weights(model_main.get_weights())
        completed_rounds += 1

    if _interrupt_requested:  # print outside of loop to let tqdm finish
        print(f"Training interrupted by user (round {completed_rounds}/{num_training_rounds}).")

    np.set_printoptions(precision=3)
    print(f"Final loss per round: {all_losses[:, -1]}")
    print(f"Average scores per round: {all_avg_scores}")
    print(f"Average winrates per round: {all_avg_winrates}")
    print(f"Average sum of rewards per round: {all_avg_sum_of_rewards}")
    print(f"Average Q-values per round: {all_avg_q_chosen}")
    print(f"Final loss (last round): {all_losses[-1, -1]:.3f}")
    print(f"Average score (last round): {all_avg_scores[-1]:.1f}")
    print(f"Average winrate (last round): {all_avg_winrates[-1]:.2f}")
    print(f"Average sum of rewards (last round): {all_avg_sum_of_rewards[-1]:.3f}")
    print(f"Average Q-value (last round): {all_avg_q_chosen[-1]:.3f}")
    with measure_time(times, "validation-play"):
        pgr.set_weights(model_main)
        sink_validation_run, kpis_validation_run = pgr.run_games(
            num_games=num_validation_games, progress_desc="Validation games")  # test run with new model
    validation_buffer = RingBuffer(max_size=num_validation_games * 30)  # 30 instead of 25 decision per game to be safe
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
    print(f"Validation average sum of rewards: {kpis_validation_run['red_avg_sum_of_rewards']}")
    print(f"Validation average Q-value: {kpis_validation_run['red_avg_q_chosen']}")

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
    print(f"Last model trained and saved to {model_path}")
    # Save best model
    model_best_path = model_path.with_name(model_path.stem + "_best.keras")
    model_best.save(model_best_path)
    print(f"Best model saved to {model_best_path}")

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
                    "init_model_path": str(init_model_path) if init_model_path is not None else None,
                    "buffer_size": buffer_size,
                    "num_warmup_games": num_warmup_games,
                    "approx_num_warmup_decisions": approx_num_warmup_decisions,
                    "num_games_per_round": num_games_per_round,
                    "batch_size": batch_size,
                    "n_epochs_per_round": n_epochs_per_round,
                    "learning_rate": learning_rate,
                    "soft_update_factor": soft_update_factor,
                    "epsilon": epsilon,
                    "reward_method": reward_method,
                    "num_training_rounds": num_training_rounds,
                    "update_target_model_every_n_rounds": update_target_model_every_n_rounds,
                    "num_validation_games": num_validation_games,
                },
                "execution_details": {
                    "num_processes": num_processes,
                    "time_spent": times,
                    "completed_rounds": completed_rounds,
                    "interrupted": _interrupt_requested,
                },
                "training_history": {
                    "validation_loss": validation_loss,
                    "validation_avg_score": kpis_validation_run['red_avg_score'],
                    "validation_avg_winrate": kpis_validation_run['red_win_rate'],
                    "validation_avg_sum_of_rewards": kpis_validation_run['red_avg_sum_of_rewards'],
                    "validation_avg_q_chosen": kpis_validation_run['red_avg_q_chosen'],
                    "final_loss_per_round": all_losses[:, -1].tolist(),
                    "losses": all_losses.tolist(),
                    "avg_scores": all_avg_scores.tolist(),
                    "avg_winrates": all_avg_winrates.tolist(),
                    "avg_sum_of_rewards": all_avg_sum_of_rewards.tolist(),
                    "avg_q_chosen": all_avg_q_chosen.tolist(),
                    "best_round": best_round,
                    "best_avg_score": float(all_avg_scores[best_round]),
                    "best_avg_winrate": float(all_avg_winrates[best_round]),
                },
            },
            f,
            indent=4)
    print(f"Training metadata saved to {json_path}")
    # Visualize if requested
    if visualize:
        print("\nVisualizing training history...")
        viz.visualize_training_run(json_path)
    # clean up
    pgr.close()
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


def load_model_weights(model: keras.Model, from_path: Path | None) -> None:
    """Load weights from file if specified"""
    print(f"Loading model weights from {from_path}")
    try:
        loaded_model = keras.models.load_model(from_path)
        loaded_weights = loaded_model.get_weights()

        # Check weight compatibility before setting
        weights = model.get_weights()
        if len(loaded_weights) != len(weights):
            raise ValueError(f"Weight incompatibility: loaded model has {len(loaded_weights)} weight arrays, "
                             f"but initialized model has {len(weights)} weight arrays. "
                             f"Model architectures must match.")

        for i, (loaded_w, main_w) in enumerate(zip(loaded_weights, weights)):
            if loaded_w.shape != main_w.shape:
                raise ValueError(f"Weight incompatibility at layer {i}: "
                                 f"loaded shape {loaded_w.shape} != initialized shape {main_w.shape}. "
                                 f"Model architectures must match.")

        # If we got here, weights are compatible
        model.set_weights(loaded_weights)
        print(f"Successfully loaded {len(loaded_weights)} weight arrays from {from_path}")

    except Exception as e:
        print(f"\nERROR: Failed to load model weights from {from_path}")
        print(f"Error details: {e}")
        raise


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    parser.add_argument("--visualize",
                        action="store_true",
                        default=False,
                        help="Visualize training history after training completes")
    parser.add_argument(
        "--init-model",
        type=Path,
        default=None,
        help="Path to a model file to load weights from. The model architecture must match the initialized model.")
    args = parser.parse_args()
    main(debug=args.debug, visualize=args.visualize, init_model_path=args.init_model)
