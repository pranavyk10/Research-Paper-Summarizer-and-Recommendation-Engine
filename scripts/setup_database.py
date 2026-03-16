#!/usr/bin/env python3
"""
Initialize MongoDB database and create indexes
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/backend')

from pymongo import MongoClient, ASCENDING, TEXT
from app.config import settings

def setup_database():
    """Create database and indexes"""
    print("Connecting to MongoDB...")
    client = MongoClient(settings.mongodb_url)
    db = client[settings.database_name]
    
    print("Creating collections and indexes...")
    
    # Papers collection
    papers = db.papers
    
    # Create indexes
    papers.create_index([("arxiv_id", ASCENDING)], unique=True)
    papers.create_index([("published", ASCENDING)])
    papers.create_index([("categories", ASCENDING)])
    papers.create_index([("title", TEXT), ("abstract", TEXT)])
    
    print("✅ Database setup complete!")
    print(f"Database: {settings.database_name}")
    print(f"Collections: {db.list_collection_names()}")

if __name__ == "__main__":
    setup_database()
