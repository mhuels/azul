# SPDX-License-Identifier: GPL-3.0-or-later

import os
import secrets
import signal
import tempfile
from multiprocessing import get_context
from pathlib import Path

from tqdm import tqdm

from azul.players.recording_player import Sink
from azul.train.custom_imports import keras
from azul.play import DisplayerMode, PlayerSpec, run
from azul.types import PlayerType, RewardTiming

_WORKER_MODEL: keras.Model | None = None  # each worker has its own model instance


def _init_worker(model_path: Path):
    """Runs once in each worker process."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # workers ignore Ctrl+C (handled by main process)
    global _WORKER_MODEL
    _WORKER_MODEL = keras.models.load_model(model_path)


def _worker_set_weights(weights):
    """Update weights in this worker."""
    global _WORKER_MODEL
    _WORKER_MODEL.set_weights(weights)
    return True


def _worker_run_game(seed: int, epsilon: float = 0., reward_timing: RewardTiming = RewardTiming.IMMEDIATE):
    """Run a single game with the given seed."""
    global _WORKER_MODEL
    return run(p1=PlayerSpec(player_type=PlayerType.DQN, model=_WORKER_MODEL),
               num_games=1,
               seeds=[seed],
               epsilon=epsilon,
               reward_timing=reward_timing,
               displayer=DisplayerMode.NONE,
               verbose=False,
               show_progress=False)


class ParallelGameRunner:

    def __init__(
            self,
            model: keras.Model,
            num_processes: int | None = None,
            reward_timing: RewardTiming = RewardTiming.IMMEDIATE,
    ):
        if num_processes is None:
            num_processes = os.cpu_count() or 1
        self.num_processes = max(1, num_processes)

        # Save ONCE so each worker can load ONCE in initializer
        tmp = tempfile.NamedTemporaryFile(suffix=".keras", delete=False)
        tmp.close()
        model.save(tmp.name)
        self.model_path = Path(tmp.name)
        self.reward_timing = reward_timing

        # each worker will load its own model instance (_WORKER_MODEL is NOT shared)
        ctx = get_context("spawn")
        self.pool = ctx.Pool(
            processes=self.num_processes,
            initializer=_init_worker,
            initargs=(self.model_path, ),
        )

    def close(self):
        if getattr(self, "pool", None) is not None:
            self.pool.close()  # prevent new tasks from being submitted
            self.pool.join()  # wait for worker processes to exit
            self.pool = None
        if getattr(self, "model_path", None) is not None:
            self.model_path.unlink(missing_ok=True)
            self.model_path = None

    def __enter__(self):
        """If used as a context manager, return self."""
        return self

    def __exit__(self, exc_type, exc, tb):
        """If used as a context manager, clean up on exit."""
        self.close()

    def __del__(self):
        """Clean up on deletion."""
        self.close()

    def set_weights(self, model: keras.Model):
        weights = model.get_weights()
        # One message per worker (chunksize=1); each worker updates its resident model
        self.pool.map(_worker_set_weights, [weights] * self.num_processes, chunksize=1)

    def run_games(self,
                  num_games: int,
                  seeds: list[int] | None = None,
                  epsilon: float = 0.,
                  show_progress: bool = True,
                  progress_desc: str = "Running games"):
        if seeds is None:
            seeds = [secrets.randbits(64) for _ in range(num_games)]

        # Each task is now a single game; workers pick them up as they become available
        async_results = self.pool.starmap(_worker_run_game,
                                          list(zip(seeds, [epsilon] * num_games, [self.reward_timing] * num_games)),
                                          chunksize=1)
        if show_progress:
            async_results = tqdm(async_results, total=num_games, desc=progress_desc)
        results = list(async_results)

        # Merge sinks + KPIs (reuse your existing merge logic)
        merged_sink = Sink()
        merged_kpis = {
            "red_total_score": 0,
            "blue_total_score": 0,
            "red_avg_score": 0,
            "blue_avg_score": 0,
            "red_win_count": 0,
            "blue_win_count": 0,
            "red_win_rate": 0,
            "blue_win_rate": 0,
            "tie_count": 0,
            "red_total_sum_of_rewards": 0,
            "red_avg_sum_of_rewards": 0,
            "red_total_q_chosen": 0,
            "red_avg_q_chosen": 0,
        }

        for sink, kpis in results:
            merged_sink.game_uuid_list.extend(sink.game_uuid_list)
            merged_sink.s_list.extend(sink.s_list)
            merged_sink.a_list.extend(sink.a_list)
            merged_sink.a_mask_list.extend(sink.a_mask_list)
            merged_sink.R_list.extend(sink.R_list)
            merged_sink.Q_chosen_list.extend(sink.Q_chosen_list)
            merged_sink.s2_list.extend(sink.s2_list)
            merged_sink.a2_mask_list.extend(sink.a2_mask_list)
            merged_sink.done_list.extend(sink.done_list)

            merged_kpis["red_total_score"] += kpis["red_total_score"]
            merged_kpis["blue_total_score"] += kpis["blue_total_score"]
            merged_kpis["red_win_count"] += kpis["red_win_count"]
            merged_kpis["blue_win_count"] += kpis["blue_win_count"]
            merged_kpis["tie_count"] += kpis["tie_count"]
            merged_kpis["red_total_sum_of_rewards"] += kpis["red_total_sum_of_rewards"]
            merged_kpis["red_total_q_chosen"] += kpis["red_total_q_chosen"]

        merged_kpis["red_avg_score"] = merged_kpis["red_total_score"] / num_games
        merged_kpis["blue_avg_score"] = merged_kpis["blue_total_score"] / num_games
        merged_kpis["red_win_rate"] = merged_kpis["red_win_count"] / num_games
        merged_kpis["blue_win_rate"] = merged_kpis["blue_win_count"] / num_games
        merged_kpis["red_avg_sum_of_rewards"] = merged_kpis["red_total_sum_of_rewards"] / num_games
        num_decisions = len(merged_sink.Q_chosen_list)
        merged_kpis["red_avg_q_chosen"] = merged_kpis[
            "red_total_q_chosen"] / num_decisions if num_decisions > 0 else float('nan')

        return merged_sink, merged_kpis
