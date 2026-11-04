"""Small shared utilities. No prompts, responses or API keys are logged."""
from __future__ import annotations
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def epoch():
    return time.time()


def append_jsonl(path: str | Path, event: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")


def read_jsonl(path: str | Path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(s) for s in f if s.strip()]


def safe_slug(value: str):
    """Safe for filesystem names AND path segments used as opaque task identifiers."""
    result = re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip(".-")
    if not result or result in (".", ".."):
        raise ValueError(f"Unsafe/empty instance id: {value!r}")
    return result[:100]
