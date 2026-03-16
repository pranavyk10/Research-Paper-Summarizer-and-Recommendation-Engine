import os
import nest_asyncio
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from app.config import settings
from app.database import connect_to_mongo, close_mongo_connection
from app.api.routes import api_router
from app.utils.logger import setup_logging

# Allow nested event loops (needed in some environments)
nest_asyncio.apply()

# Ensure logs directory exists before setting up logging
os.makedirs("logs", exist_ok=True)
setup_logging()

from loguru import logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle: startup and shutdown."""
    # ── Startup ──────────────────────────────────────────
    logger.info("Starting Research Paper AI...")
    await connect_to_mongo()
    logger.info("✅ MongoDB connected")
    logger.info("✅ Services ready (models load lazily on first request)")
    logger.info(f"✅ API docs available at http://{settings.api_host}:{settings.api_port}/docs")

    yield  # App runs here

    # ── Shutdown ─────────────────────────────────────────
    logger.info("Shutting down...")
    await close_mongo_connection()
    logger.info("✅ Shutdown complete")


app = FastAPI(
    title="Research Paper AI",
    description=(
        "AI-powered research paper assistant with:\n"
        "- 🔍 arXiv paper search & storage\n"
        "- 📝 Abstractive summarization (BART)\n"
        "- 🎯 Semantic recommendations (FAISS + cosine similarity)\n"
        "- 🤖 RAG Q&A (flan-t5-base, 100% free & local)"
    ),
    version="2.0.0",
    lifespan=lifespan,
)

# ── CORS ─────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routes ───────────────────────────────────────────────────────────────────
app.include_router(api_router, prefix="/api/v1")


@app.get("/", tags=["Health"])
async def root():
    return {
        "message": "Research Paper AI API",
        "version": "2.0.0",
        "docs": "/docs",
        "endpoints": {
            "papers": "/api/v1/papers",
            "summarize": "/api/v1/summarize",
            "recommend": "/api/v1/recommend",
            "rag": "/api/v1/rag",
        },
    }


@app.get("/health", tags=["Health"])
async def health_check():
    return {"status": "healthy", "version": "2.0.0"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.api_reload,
    )
