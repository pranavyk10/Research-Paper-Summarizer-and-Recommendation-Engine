# backend/app/database.py
# ─────────────────────────────────────────────────────────────────────────────
# Phase 2 Change 2: Added search_cache collection with TTL index (auto-expires
# after settings.cache_ttl_seconds, default 3600s = 1 hour).
# Added get_cached_search() / set_cached_search() helpers so services don't
# repeat Mongo logic. Cache hit path: ~50ms vs 60–90s live arXiv call.
# ─────────────────────────────────────────────────────────────────────────────

from datetime import datetime, timezone
from typing import Any, List, Optional

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from pymongo import ASCENDING, TEXT, MongoClient
from pymongo.errors import DuplicateKeyError

from app.config import settings
from loguru import logger


class Database:
    client: AsyncIOMotorClient = None


db = Database()


# ── Connection ────────────────────────────────────────────────────────────────

async def connect_to_mongo():
    """Connect to MongoDB and create all indexes (papers + cache)."""
    try:
        db.client = AsyncIOMotorClient(settings.mongodb_url)
        await db.client.admin.command("ping")
        logger.info("Successfully connected to MongoDB")
        await _create_indexes()
    except Exception as e:
        logger.error(f"Error connecting to MongoDB: {e}")
        raise


async def close_mongo_connection():
    """Close MongoDB connection."""
    if db.client:
        db.client.close()
        logger.info("MongoDB connection closed")


def get_database() -> AsyncIOMotorDatabase:
    """Get async database instance."""
    if db.client is None:
        raise RuntimeError(
            "Database not initialized. Ensure connect_to_mongo() ran at startup."
        )
    return db.client[settings.database_name]


def get_sync_database():
    """Synchronous client — for scripts only (setup_database.py, etc.)."""
    client = MongoClient(settings.mongodb_url)
    return client[settings.database_name]


# ── Index Creation ────────────────────────────────────────────────────────────

async def _create_indexes():
    """
    Create all MongoDB indexes on startup.
    Motor's create_index is idempotent — safe to re-run on every boot.
    """
    database = db.client[settings.database_name]

    # ── papers collection ─────────────────────────────────────────────────────
    papers = database["papers"]
    await papers.create_index([("arxiv_id", ASCENDING)], unique=True)
    await papers.create_index([("title", TEXT), ("abstract", TEXT)])
    await papers.create_index([("categories", ASCENDING)])
    await papers.create_index([("published", ASCENDING)])
    logger.info("papers indexes created/verified")

    # ── search_cache collection ───────────────────────────────────────────────
    # Phase 2 Change 2: Two indexes:
    #   1. unique index on query_key  → fast O(1) lookup, prevents duplicates
    #   2. TTL index on created_at    → MongoDB daemon auto-deletes docs after
    #      expireAfterSeconds seconds (default 3600 = 1 hour).
    #      MongoDB TTL monitor runs every ~60s, so actual expiry ≤ expiry + 60s.
    search_cache = database["search_cache"]
    await search_cache.create_index("query_key", unique=True)
    await search_cache.create_index(
        "created_at",
        expireAfterSeconds=settings.cache_ttl_seconds,   # 3600 by default
    )
    logger.info(
        f"search_cache TTL index created "
        f"(expires after {settings.cache_ttl_seconds}s)"
    )

    # ── paper_chunks collection ───────────────────────────────────────────────
    paper_chunks = database["paper_chunks"]
    await paper_chunks.create_index(
        [("arxiv_id", ASCENDING), ("chunk_index", ASCENDING)], unique=True
    )
    await paper_chunks.create_index([("arxiv_id", ASCENDING)])
    logger.info("paper_chunks indexes created/verified")

    # ── users collection ──────────────────────────────────────────────────────
    users = database["users"]
    await users.create_index([("email", ASCENDING)], unique=True)
    logger.info("users indexes created/verified")

    # ── collections collection ────────────────────────────────────────────────
    collections = database["collections"]
    await collections.create_index(
        [("user_id", ASCENDING), ("name", ASCENDING)], unique=True
    )
    logger.info("collections indexes created/verified")

    # ── user_summaries collection ─────────────────────────────────────────────
    user_summaries = database["user_summaries"]
    await user_summaries.create_index([("user_id", ASCENDING), ("arxiv_id", ASCENDING)])
    await user_summaries.create_index([("user_id", ASCENDING), ("created_at", ASCENDING)])
    logger.info("user_summaries indexes created/verified")


# ── Cache Helpers ─────────────────────────────────────────────────────────────
# These are the ONLY functions that should touch the search_cache collection.
# All services import from here — no raw Mongo code in service files.

async def get_cached_search(query_key: str) -> Optional[List[dict]]:
    """
    Look up a cached arXiv search result by its cache key.

    Returns:
        List of paper dicts if cache hit, None if miss (or expired).

    Cache key format (set by arxiv_service):
        "{query.lower().strip()}|{category or ''}|{max_results}"
    """
    database = get_database()
    doc = await database["search_cache"].find_one({"query_key": query_key})
    if doc:
        papers = doc.get("papers", [])
        age_seconds = (
            datetime.now(timezone.utc) - doc["created_at"].replace(tzinfo=timezone.utc)
        ).total_seconds()
        logger.info(
            f"Cache HIT: '{query_key}' "
            f"({len(papers)} papers, age={age_seconds:.0f}s)"
        )
        return papers
    logger.debug(f"Cache MISS: '{query_key}'")
    return None


async def set_cached_search(query_key: str, papers: List[Any]) -> None:
    """
    Store arXiv search results in the cache.

    papers: list of PaperCreate objects OR plain dicts.
    They are serialized to dicts before storage so Pydantic models work fine.

    Uses upsert so a race condition (two concurrent misses) is harmless —
    the second write simply overwrites the first with the same data.
    """
    database = get_database()

    # Serialize PaperCreate → dict if needed
    serialized = []
    for p in papers:
        if hasattr(p, "model_dump"):          # Pydantic v2
            serialized.append(p.model_dump())
        elif hasattr(p, "dict"):              # Pydantic v1
            serialized.append(p.dict())
        else:
            serialized.append(p)

    doc = {
        "query_key": query_key,
        "papers": serialized,
        "paper_count": len(serialized),
        # created_at must be a datetime for the TTL index to work.
        # MongoDB TTL monitor compares this field against the current UTC time.
        "created_at": datetime.now(timezone.utc),
    }

    try:
        await database["search_cache"].update_one(
            {"query_key": query_key},
            {"$set": doc},
            upsert=True,
        )
        logger.info(
            f"Cache SET: '{query_key}' → {len(serialized)} papers stored"
        )
    except DuplicateKeyError:
        # Another request wrote the same key a millisecond earlier — fine.
        logger.debug(f"Cache SET race condition ignored for '{query_key}'")
    except Exception as e:
        # Cache write failure should NEVER crash the main request.
        logger.warning(f"Cache write failed for '{query_key}': {e}")


async def invalidate_cached_search(query_key: str) -> bool:
    """
    Manually delete a single cache entry (e.g., for admin force-refresh).
    Returns True if a document was deleted, False if key wasn't found.
    """
    database = get_database()
    result = await database["search_cache"].delete_one({"query_key": query_key})
    if result.deleted_count:
        logger.info(f"Cache invalidated: '{query_key}'")
        return True
    return False


async def clear_all_cache() -> int:
    """
    Delete ALL entries from the search_cache collection.
    Returns the number of documents deleted.
    """
    database = get_database()
    result = await database["search_cache"].delete_many({})
    logger.info(f"Cache cleared: {result.deleted_count} entries removed")
    return result.deleted_count