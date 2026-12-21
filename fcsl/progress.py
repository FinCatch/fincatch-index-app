"""Machine-readable progress lines for the app's progress bar (fcsl/app/static/index.html parses them from
the run log). One line per step: `@@progress {"level": "session"|"step", "label": ..., "i": ..., "n": ...}`.
Harmless in plain logs (cron, CI)."""
from __future__ import annotations

import json
import os
import threading

_lock = threading.Lock()


def report(label: str, i: int | None = None, n: int | None = None, level: str = "step") -> None:
    with _lock:
        print("@@progress " + json.dumps({"level": level, "label": label, "i": i, "n": n}), flush=True)


def stop_requested() -> bool:
    """True once the app asked this run to stop (it creates the file named by FCI_STOP_FILE). Runs check it
    only between indices and trading days, so a stop never leaves an index half-updated."""
    p = os.environ.get("FCI_STOP_FILE")
    return bool(p) and os.path.exists(p)


class Counter:
    """Thread-safe i-of-n reporter for parallel work (evidence packs, agent memos)."""

    def __init__(self, label: str, n: int):
        self.label, self.n, self.i = label, n, 0
        self._lock = threading.Lock()
        report(label, 0, n)

    def tick(self) -> None:
        with self._lock:
            self.i += 1
            i = self.i
        report(self.label, i, self.n)
