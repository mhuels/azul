from __future__ import annotations

import os
import secrets
import tempfile
from multiprocessing import get_context
from typing import Optional

import keras

from players.recording_player import Sink
from runner import run_simple

_WORKER_MODEL: Optional[keras.Model] = None


def _init_worker(model_path: str):
    """Runs once in each worker process."""
    global _WORKER_MODEL
    _WORKER_MODEL = keras.models.load_model(model_path)


def _worker_set_weights(weights):
    """Update weights in this worker."""
    global _WORKER_MODEL
    _WORKER_MODEL.set_weights(weights)
    return True


def _worker_run_games(args):
    """args = (num_games, seeds)"""
    global _WORKER_MODEL
    num_games, seeds = args
    return run_simple(
        model=_WORKER_MODEL,
        num_games=num_games,
        seeds=seeds,
        verbose=False,
        show_progress=False,
    )


class ParallelGameRunner:

    def __init__(self, model: keras.Model, num_processes: int | None = None):
        if num_processes is None:
            num_processes = os.cpu_count() or 1
        self.num_processes = max(1, num_processes)

        # Save ONCE so each worker can load ONCE in initializer
        tmp = tempfile.NamedTemporaryFile(suffix=".keras", delete=False)
        tmp.close()
        model.save(tmp.name)
        self.model_path = tmp.name

        # Windows -> spawn context explicitly (recommended for clarity)
        ctx = get_context("spawn")
        self.pool = ctx.Pool(
            processes=self.num_processes,
            initializer=_init_worker,
            initargs=(self.model_path, ),
        )

    def close(self):
        if getattr(self, "pool", None) is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None
        if getattr(self, "model_path", None) is not None:
            try:
                os.unlink(self.model_path)
            except OSError:
                pass
            self.model_path = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def set_weights(self, model: keras.Model):
        weights = model.get_weights()
        # One message per worker; each worker updates its resident model
        self.pool.map(_worker_set_weights, [weights] * self.num_processes, chunksize=1)

    def run_games(self, num_games: int, seeds: list[int] | None = None):
        if seeds is None:
            seeds = [secrets.randbits(64) for _ in range(num_games)]

        # Partition seeds
        n = self.num_processes
        base = num_games // n
        rem = num_games % n

        worker_args = []
        offset = 0
        for i in range(n):
            k = base + (1 if i < rem else 0)
            if k:
                worker_args.append((k, seeds[offset:offset + k]))
                offset += k

        results = self.pool.map(_worker_run_games, worker_args, chunksize=1)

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
        }

        for sink, kpis in results:
            merged_sink.game_uuid_list.extend(sink.game_uuid_list)
            merged_sink.s_list.extend(sink.s_list)
            merged_sink.a_list.extend(sink.a_list)
            merged_sink.a_mask_list.extend(sink.a_mask_list)
            merged_sink.R_list.extend(sink.R_list)
            merged_sink.s2_list.extend(sink.s2_list)
            merged_sink.a2_mask_list.extend(sink.a2_mask_list)
            merged_sink.done_list.extend(sink.done_list)

            merged_kpis["red_total_score"] += kpis["red_total_score"]
            merged_kpis["blue_total_score"] += kpis["blue_total_score"]
            merged_kpis["red_win_count"] += kpis["red_win_count"]
            merged_kpis["blue_win_count"] += kpis["blue_win_count"]
            merged_kpis["tie_count"] += kpis["tie_count"]

        merged_kpis["red_avg_score"] = merged_kpis["red_total_score"] / num_games
        merged_kpis["blue_avg_score"] = merged_kpis["blue_total_score"] / num_games
        merged_kpis["red_win_rate"] = merged_kpis["red_win_count"] / num_games
        merged_kpis["blue_win_rate"] = merged_kpis["blue_win_count"] / num_games

        return merged_sink, merged_kpis
