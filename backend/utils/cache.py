"""
Caching layer with Redis support and in-memory LRU fallback.
"""

import json
import logging
import hashlib
from typing import Optional, Any
from functools import lru_cache
from collections import OrderedDict
from config import get_settings

logger = logging.getLogger(__name__)


class InMemoryCache:
    """Simple LRU cache with TTL support."""

    def __init__(self, max_size: int = 500):
        self._cache: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._max_size = max_size

    async def get(self, key: str) -> Optional[str]:
        """Get value from cache."""
        import time
        if key in self._cache:
            ttl_expiry, value = self._cache[key]
            if time.time() < ttl_expiry:
                self._cache.move_to_end(key)
                return value
            else:
                del self._cache[key]
        return None

    async def set(self, key: str, value: str, ttl: int = 3600):
        """Set value in cache with TTL."""
        import time
        if len(self._cache) >= self._max_size:
            self._cache.popitem(last=False)
        self._cache[key] = (time.time() + ttl, value)

    async def delete(self, key: str):
        """Delete a key from cache."""
        self._cache.pop(key, None)

    async def clear(self):
        """Clear all cache."""
        self._cache.clear()


class CacheManager:
    """
    Cache manager supporting Redis and in-memory fallback.
    """

    def __init__(self):
        self._redis = None
        self._fallback = InMemoryCache()
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    async def connect(self) -> bool:
        """Connect to Redis if enabled."""
        settings = get_settings()

        if not settings.redis_enabled:
            logger.info("Redis disabled. Using in-memory cache.")
            return False

        try:
            import redis.asyncio as redis
            self._redis = redis.from_url(settings.redis_uri)
            await self._redis.ping()
            self._connected = True
            logger.info("Connected to Redis")
            return True
        except Exception as e:
            logger.warning(f"Redis connection failed: {e}. Using in-memory cache.")
            self._connected = False
            return False

    async def disconnect(self):
        if self._redis:
            await self._redis.close()

    def _make_key(self, prefix: str, text: str) -> str:
        """Generate a cache key."""
        text_hash = hashlib.sha256(text.strip().lower().encode()).hexdigest()[:16]
        return f"fosd:{prefix}:{text_hash}"

    async def get_detection(self, text: str, mode: str) -> Optional[dict]:
        """Get cached detection result."""
        key = self._make_key(f"detect:{mode}", text)
        raw = await self._get(key)
        if raw:
            return json.loads(raw)
        return None

    async def set_detection(self, text: str, mode: str, result: dict):
        """Cache detection result."""
        settings = get_settings()
        key = self._make_key(f"detect:{mode}", text)
        await self._set(key, json.dumps(result), settings.cache_ttl_seconds)

    async def get_poem(self, text: str, style: str) -> Optional[dict]:
        """Get cached poem."""
        key = self._make_key(f"poem:{style}", text)
        raw = await self._get(key)
        if raw:
            return json.loads(raw)
        return None

    async def set_poem(self, text: str, style: str, result: dict):
        """Cache poem result."""
        settings = get_settings()
        key = self._make_key(f"poem:{style}", text)
        await self._set(key, json.dumps(result), settings.cache_ttl_seconds)

    async def _get(self, key: str) -> Optional[str]:
        if self._connected and self._redis:
            return await self._redis.get(key)
        return await self._fallback.get(key)

    async def _set(self, key: str, value: str, ttl: int = 3600):
        if self._connected and self._redis:
            await self._redis.set(key, value, ex=ttl)
        else:
            await self._fallback.set(key, value, ttl)
