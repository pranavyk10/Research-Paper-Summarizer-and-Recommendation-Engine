#!/usr/bin/env python3
"""
STEP 4 — Build the FAISS index from all papers in MongoDB.
Usage: python scripts/build_index.py
Run AFTER: populate_data.py
"""
import sys
import os
import asyncio
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

from app.database import connect_to_mongo, close_mongo_connection


async def build_index():
    print("Connecting to MongoDB...")
    await connect_to_mongo()

    # Import AFTER connect to avoid crash-at-import
    from app.services.recommendation_service import recommendation_service

    print("Building FAISS index...")
    await recommendation_service.rebuild_index()

    total = len(recommendation_service.paper_ids)
    print(f"✅ FAISS index built with {total} papers")
    print(f"   Saved to: {recommendation_service.index_path}")

    await close_mongo_connection()


if __name__ == "__main__":
    asyncio.run(build_index())
