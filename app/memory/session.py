from __future__ import annotations

from typing import Any, Dict, List, Optional

import redis.asyncio as redis

from app.core.utils import from_json, to_json


class SessionMemoryService:
    def __init__(self, redis_client: redis.Redis, ttl_seconds: int) -> None:
        self.redis = redis_client
        self.ttl_seconds = ttl_seconds

    def _session_key(self, session_id: str) -> str:
        return "agentic-rag:session:{session_id}".format(session_id=session_id)

    def _cache_key(self, query_hash: str) -> str:
        return "agentic-rag:cache:{query_hash}".format(query_hash=query_hash)

    async def append_turn(self, session_id: str, role: str, content: str) -> None:
        key = self._session_key(session_id)
        payload = {"role": role, "content": content}
        await self.redis.rpush(key, to_json(payload))
        await self.redis.expire(key, self.ttl_seconds)

    async def get_recent_context(self, session_id: str, limit: int = 8) -> List[str]:
        key = self._session_key(session_id)
        raw_items = await self.redis.lrange(key, -limit, -1)
        messages = []
        for raw in raw_items:
            item = from_json(raw, {})
            role = item.get("role", "unknown")
            content = item.get("content", "")
            messages.append("{role}: {content}".format(role=role, content=content))
        return messages

    async def get_cached_response(self, query_hash: str) -> Optional[Dict[str, Any]]:
        payload = await self.redis.get(self._cache_key(query_hash))
        if payload is None:
            return None
        return from_json(payload, None)

    async def cache_response(self, query_hash: str, payload: Dict[str, Any], ttl_seconds: int) -> None:
        await self.redis.set(self._cache_key(query_hash), to_json(payload), ex=ttl_seconds)

    async def clear_response_cache(self) -> None:
        cursor = 0
        pattern = "agentic-rag:cache:*"
        while True:
            cursor, keys = await self.redis.scan(cursor=cursor, match=pattern, count=100)
            if keys:
                await self.redis.delete(*keys)
            if cursor == 0:
                break

    async def healthcheck(self) -> bool:
        await self.redis.ping()
        return True
