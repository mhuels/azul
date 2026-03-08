# SPDX-License-Identifier: GPL-3.0-or-later

import time


class measure_time:
    """Context manager for measuring and accumulating execution time."""

    def __init__(self, times_dict: dict, key: str):
        """
        Args:
            times_dict: Dictionary to store accumulated times
            key: Key name for this measurement
        """
        self.times_dict = times_dict
        self.key = key
        self.start = None

    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = time.time() - self.start
        if self.key not in self.times_dict:
            self.times_dict[self.key] = 0.0
        self.times_dict[self.key] += elapsed
        return False
