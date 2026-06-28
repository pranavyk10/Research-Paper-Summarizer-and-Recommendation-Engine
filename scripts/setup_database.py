#!/usr/bin/env python3
"""
STEP 1 — Initialize MongoDB database, create all collections and indexes.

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
    print("Connecting to MongoDB...")
    client = MongoClient(settings.mongodb_url)
    db = client[settings.database_name]

    print("\n[1/5] Setting up 'papers' collection...")
    papers = db["papers"]
    papers.create_index([("arxiv_id", ASCENDING)], unique=True)
    papers.create_index([("published", ASCENDING)])
    papers.create_index([("categories", ASCENDING)])
    papers.create_index([("title", TEXT), ("abstract", TEXT)])
    print("      papers indexes created")

    print("\n[2/5] Setting up 'search_cache' collection...")
    cache = db["search_cache"]
    cache.create_index("query_key", unique=True)
    ttl_seconds = settings.cache_ttl_seconds
    cache.create_index("created_at", expireAfterSeconds=ttl_seconds)
    print(f"      search_cache TTL index ({ttl_seconds}s)")

    print("\n[3/5] Setting up 'paper_chunks' collection...")
    chunks = db["paper_chunks"]
    chunks.create_index([("arxiv_id", ASCENDING), ("chunk_index", ASCENDING)], unique=True)
    chunks.create_index([("arxiv_id", ASCENDING)])
    print("      paper_chunks indexes created")

    print("\n[4/5] Setting up 'users' collection...")
    users = db["users"]
    users.create_index([("email", ASCENDING)], unique=True)
    print("      users indexes created")

    print("\n[5/5] Setting up 'collections' and 'user_summaries'...")
    collections = db["collections"]
    collections.create_index([("user_id", ASCENDING), ("name", ASCENDING)], unique=True)
    user_summaries = db["user_summaries"]
    user_summaries.create_index([("user_id", ASCENDING), ("arxiv_id", ASCENDING)])
    user_summaries.create_index([("user_id", ASCENDING), ("created_at", ASCENDING)])
    print("      collections and user_summaries indexes created")

    print("\n" + "=" * 55)
    print("  Database setup complete!")
    print(f"  Database : {settings.database_name}")
    print(f"  MongoDB  : {settings.mongodb_url}")
    print(f"  Collections: {', '.join(db.list_collection_names()) or 'none yet'}")
    print("=" * 55)

    client.close()


if __name__ == "__main__":
    setup_database()
