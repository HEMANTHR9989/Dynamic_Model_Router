"""Small persistent counters for router decision sources."""

import json
import threading
from datetime import datetime, timezone
from pathlib import Path


STATS_FILE = Path(__file__).resolve().parent / "router_source_counts.json"
_WRITE_LOCK = threading.Lock()
_DEFAULTS = {
    "total_requests": 0,
    "classifier_accepted": 0,
    "llm_fallback_attempts": 0,
    "llm_valid_labels": 0,
    "medium_defaults": 0,
}


def read_counts() -> dict:
    if not STATS_FILE.exists():
        return dict(_DEFAULTS)
    try:
        stored = json.loads(STATS_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return dict(_DEFAULTS)
    return {**_DEFAULTS, **{key: stored.get(key, value) for key, value in _DEFAULTS.items()}}


def record_decision(*, classifier_accepted: bool, llm_attempted: bool, llm_valid: bool) -> dict:
    with _WRITE_LOCK:
        counts = read_counts()
        counts["total_requests"] += 1
        if classifier_accepted:
            counts["classifier_accepted"] += 1
        if llm_attempted:
            counts["llm_fallback_attempts"] += 1
        if llm_valid:
            counts["llm_valid_labels"] += 1
        if llm_attempted and not llm_valid:
            counts["medium_defaults"] += 1

        payload = {
            **counts,
            "llm_fallback_share": (
                counts["llm_fallback_attempts"] / counts["total_requests"]
                if counts["total_requests"]
                else 0.0
            ),
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        temporary = STATS_FILE.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.replace(STATS_FILE)
        return payload
