from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from pymongo import MongoClient
from pymongo import ASCENDING, TEXT
from app.config import settings
from loguru import logger


class Database:
    client: AsyncIOMotorClient = None


db = Database()


async def connect_to_mongo():
    """Connect to MongoDB and create indexes."""
    try:
        db.client = AsyncIOMotorClient(settings.mongodb_url)
        await db.client.admin.command('ping')
        logger.info("Successfully connected to MongoDB")
        await _create_indexes()
    except Exception as e:
        logger.error(f"Error connecting to MongoDB: {e}")
        raise


async def _create_indexes():
    """Create necessary indexes for performance."""
    database = db.client[settings.database_name]
    papers = database["papers"]

    # Unique index on arxiv_id
    await papers.create_index([("arxiv_id", ASCENDING)], unique=True)
    # Text index for full-text search
    await papers.create_index([("title", TEXT), ("abstract", TEXT)])
    # Category index for filtering
    await papers.create_index([("categories", ASCENDING)])
    logger.info("MongoDB indexes created/verified")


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
    """Synchronous client for scripts only."""
    client = MongoClient(settings.mongodb_url)
    return client[settings.database_name]
