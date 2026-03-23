from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any, Iterable, List

import orjson


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def normalize_query(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text.strip().lower())
    return cleaned


def stable_hash(*parts: str) -> str:
    hasher = hashlib.sha256()
    for part in parts:
        hasher.update(part.encode("utf-8"))
        hasher.update(b"::")
    return hasher.hexdigest()


def checksum_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def to_json(data: Any) -> str:
    return orjson.dumps(data).decode("utf-8")


def from_json(payload: str, default: Any) -> Any:
    if not payload:
        return default
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return default


def dedupe_preserve_order(items: Iterable[str]) -> List[str]:
    seen = set()
    output = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        output.append(item)
    return output


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(value, upper))
