# SPDX-License-Identifier: GPL-3.0-or-later

from collections import deque


class ClickEventBroker:

    def __init__(self):
        self._queue = deque()

    def push(self, event_id: str) -> None:
        self._queue.append(event_id)

    def poll(self) -> str | None:
        if not self._queue:
            return None
        return self._queue.popleft()

    def clear(self) -> None:
        self._queue.clear()
