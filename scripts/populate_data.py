#!/usr/bin/env python3
"""
STEP 3 — Populate MongoDB with initial papers and build FAISS index.
Usage: python scripts/populate_data.py
Run AFTER: setup_database.py
"""
import sys
import os
import asyncio
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

from app.database import connect_to_mongo, close_mongo_connection, get_database
from app.services.arxiv_service import arxiv_service
from app.services.embedding_service import embedding_service

# Topics to seed the database with
SEED_QUERIES = [
    ("transformer neural network", "cs.LG", 15),
    ("large language models", "cs.CL", 15),
    ("diffusion models image generation", "cs.CV", 10),
    ("reinforcement learning robotics", "cs.RO", 10),
    ("graph neural networks", "cs.LG", 10),
]


async def populate():
    print("Connecting to MongoDB...")
    await connect_to_mongo()
    db = get_database()

    total_stored = 0

    for query, category, max_results in SEED_QUERIES:
        print(f"\nFetching: '{query}' [{category}] (max {max_results})...")
        try:
            papers = await arxiv_service.search_papers(
                query, max_results=max_results, category=category
            )

            for paper in papers:
                paper_dict = paper.model_dump()

                # Generate embedding
                try:
                    embedding = await embedding_service.embed_paper(
                        paper.title, paper.abstract
                    )
                    paper_dict["embedding"] = embedding
                except Exception as e:
                    print(f"  ⚠ Embedding failed for {paper.arxiv_id}: {e}")
                    paper_dict["embedding"] = None

                result = await db.papers.update_one(
                    {"arxiv_id": paper.arxiv_id},
                    {"$set": paper_dict},
                    upsert=True,
                )
                if result.upserted_id or result.modified_count:
                    total_stored += 1

            print(f"  ✅ Stored {len(papers)} papers")

        except Exception as e:
            print(f"  ❌ Failed for '{query}': {e}")

    total_in_db = await db.papers.count_documents({})
    print(f"\n✅ Total papers in database: {total_in_db}")
    print(f"✅ New papers added this run: {total_stored}")

    await close_mongo_connection()


if __name__ == "__main__":
    asyncio.run(populate())
