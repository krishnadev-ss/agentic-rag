from __future__ import annotations

from app.core.utils import normalize_query, stable_hash


def test_normalize_query_compacts_whitespace():
    assert normalize_query("  Hello   World  ") == "hello world"


def test_stable_hash_is_deterministic():
    assert stable_hash("hello", "world") == stable_hash("hello", "world")
