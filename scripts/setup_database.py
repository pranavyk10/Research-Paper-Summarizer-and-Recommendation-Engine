#!/usr/bin/env python3
"""
STEP 1 — Initialize MongoDB database, create all collections and indexes.

Phase 2 Change 21: Added search_cache collection with:
  - unique index on query_key  → fast lookups
  - TTL index on created_at    → auto-expires after 3600s (1 hour)

Usage:
    python scripts/setup_database.py

Run BEFORE: populate_data.py, build_index.py
"""

import sys
import os
sys.path.append(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/backend"
)

from pymongo import MongoClient, ASCENDING, TEXT
from app.config import settings


def setup_database():
    """Create all collections, indexes, and the TTL cache collection."""
    print("Connecting to MongoDB...")
    client = MongoClient(settings.mongodb_url)
    db = client[settings.database_name]

    # ── papers collection ─────────────────────────────────────────────────────
    print("\n[1/2] Setting up 'papers' collection...")
    papers = db["papers"]

    papers.create_index([("arxiv_id", ASCENDING)], unique=True)
    print("      ✅ unique index on arxiv_id")

    papers.create_index([("published", ASCENDING)])
    print("      ✅ index on published (date range queries)")

    papers.create_index([("categories", ASCENDING)])
    print("      ✅ index on categories (filter queries)")

    papers.create_index([("title", TEXT), ("abstract", TEXT)])
    print("      ✅ text index on title + abstract (full-text search)")

    # ── search_cache collection ───────────────────────────────────────────────
    # Phase 2 Change 21:
    # The TTL index (expireAfterSeconds) tells MongoDB's background TTL monitor
    # to automatically delete documents where:
    #     created_at < (current UTC time − expireAfterSeconds)
    # The monitor runs every ~60 seconds, so actual deletion can be up to 60s
    # late — this is fine for a search cache.
    #
    # IMPORTANT: created_at must be stored as a BSON Date (Python datetime),
    # not a string. The cache_service.py / database.py helpers handle this.
    print("\n[2/2] Setting up 'search_cache' collection...")
    cache = db["search_cache"]

    cache.create_index("query_key", unique=True)
    print("      ✅ unique index on query_key")

    ttl_seconds = settings.cache_ttl_seconds   # default 3600
    cache.create_index("created_at", expireAfterSeconds=ttl_seconds)
    print(
        f"      ✅ TTL index on created_at "
        f"(auto-expires after {ttl_seconds}s = {ttl_seconds // 60} minutes)"
    )

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("  ✅ Database setup complete!")
    print(f"  Database : {settings.database_name}")
    print(f"  MongoDB  : {settings.mongodb_url}")
    collection_names = db.list_collection_names()
    print(f"  Collections ({len(collection_names)}): {', '.join(collection_names) or 'none yet'}")
    print(
        f"\n  ℹ  search_cache entries auto-expire after "
        f"{ttl_seconds // 60} minutes via MongoDB TTL monitor.\n"
        "  ℹ  No Redis or external cron job needed."
    )
    print("=" * 55)

    client.close()


if __name__ == "__main__":
    setup_database()