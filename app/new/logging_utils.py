"""One-line JSON events to stdout and to a JSONL file (input for /stats and offline analysis)."""

from __future__ import annotations

import json
import os
import threading
from datetime import UTC, datetime

from . import config

_lock = threading.Lock()


def _append(path: str, record: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with _lock:
        # Size-based rotation (keeps <file> + <file>.1) so a small VPS disk never fills up.
        try:
            if os.path.getsize(path) > config.LOG_MAX_MB * 1024 * 1024:
                os.replace(path, path + ".1")
        except FileNotFoundError:
            pass
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")


def log_event(**fields) -> dict:
    record = {"ts": datetime.now(UTC).isoformat(timespec="milliseconds"), **fields}
    print(json.dumps(record, default=str), flush=True)
    try:
        _append(config.EVENT_LOG_PATH, record)
    except OSError:
        pass  # logging must never break a request
    return record


def log_eval(record: dict) -> None:
    try:
        _append(config.EVAL_LOG_PATH, record)
    except OSError:
        pass
