"""
Database layer with async MongoDB (Motor) and in-memory fallback.
"""

import logging
from datetime import datetime, timezone
from typing import Optional, Any
from config import get_settings

try:
    from motor.motor_asyncio import AsyncIOMotorClient
except ImportError:
    AsyncIOMotorClient = None

logger = logging.getLogger(__name__)


class InMemoryStore:
    """Fallback in-memory store when MongoDB is unavailable."""

    def __init__(self):
        self._collections: dict[str, list[dict]] = {
            "analyses": [],
            "poems": [],
            "feedback": [],
        }

    async def insert(self, collection: str, document: dict) -> str:
        """Insert a document. Returns a fake ID."""
        import uuid
        doc_id = str(uuid.uuid4())
        document["_id"] = doc_id
        document["created_at"] = datetime.now(timezone.utc).isoformat()
        self._collections.setdefault(collection, []).append(document)
        # Keep only last 1000 entries per collection
        if len(self._collections[collection]) > 1000:
            self._collections[collection] = self._collections[collection][-1000:]
        return doc_id

    async def find(self, collection: str, query: dict, limit: int = 10) -> list[dict]:
        """Simple in-memory find (matches all fields in query)."""
        results = []
        for doc in reversed(self._collections.get(collection, [])):
            match = all(doc.get(k) == v for k, v in query.items())
            if match:
                results.append(doc)
                if len(results) >= limit:
                    break
        return results

    async def count(self, collection: str) -> int:
        return len(self._collections.get(collection, []))


class Database:
    """
    Database abstraction layer.
    Uses MongoDB when available, falls back to in-memory store.
    """

    def __init__(self):
        self._client: Optional[AsyncIOMotorClient] = None
        self._db = None
        self._fallback = InMemoryStore()
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    async def connect(self) -> bool:
        """Connect to MongoDB."""
        settings = get_settings()

        if not settings.mongodb_enabled or AsyncIOMotorClient is None:
            logger.info("MongoDB disabled or motor not installed. Using in-memory store.")
            return False

        try:
            self._client = AsyncIOMotorClient(
                settings.mongodb_uri,
                serverSelectionTimeoutMS=3000,
            )
            # Test connection
            await self._client.admin.command("ping")
            self._db = self._client[settings.mongodb_db_name]
            self._connected = True
            logger.info(f"Connected to MongoDB: {settings.mongodb_db_name}")
            return True
        except Exception as e:
            logger.warning(f"MongoDB connection failed: {e}. Using in-memory store.")
            self._connected = False
            return False

    async def disconnect(self):
        """Disconnect from MongoDB."""
        if self._client:
            self._client.close()
            self._connected = False

    async def save_analysis(self, text: str, devices: list[dict], mode: str, processing_time: float) -> str:
        """Save a detection analysis result."""
        doc = {
            "text": text,
            "devices": devices,
            "mode": mode,
            "processing_time_ms": processing_time,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        if self._connected and self._db:
            result = await self._db.analyses.insert_one(doc)
            return str(result.inserted_id)
        else:
            return await self._fallback.insert("analyses", doc)

    async def save_poem(self, original_text: str, poem: str, devices_used: list[str], style: str) -> str:
        """Save a generated poem."""
        doc = {
            "original_text": original_text,
            "poem": poem,
            "devices_used": devices_used,
            "style": style,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        if self._connected and self._db:
            result = await self._db.poems.insert_one(doc)
            return str(result.inserted_id)
        else:
            return await self._fallback.insert("poems", doc)

    async def save_feedback(self, feedback: dict) -> str:
        """Save user feedback."""
        feedback["created_at"] = datetime.now(timezone.utc).isoformat()

        if self._connected and self._db:
            result = await self._db.feedback.insert_one(feedback)
            return str(result.inserted_id)
        else:
            return await self._fallback.insert("feedback", feedback)

    async def get_recent_analyses(self, limit: int = 10) -> list[dict]:
        """Get recent analyses."""
        if self._connected and self._db:
            cursor = self._db.analyses.find().sort("created_at", -1).limit(limit)
            return await cursor.to_list(length=limit)
        else:
            return await self._fallback.find("analyses", {}, limit)

    async def get_feedback_count(self) -> int:
        if self._connected and self._db:
            return await self._db.feedback.count_documents({})
        return await self._fallback.count("feedback")
