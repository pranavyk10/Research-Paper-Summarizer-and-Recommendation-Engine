import os
import time
import nest_asyncio
from contextlib import asynccontextmanager

from app.utils.model_cache import configure_model_cache

configure_model_cache()

import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from app.config import settings
from app.database import connect_to_mongo, close_mongo_connection
from app.api.routes import api_router
from app.utils.logger import setup_logging

nest_asyncio.apply()
os.makedirs("logs", exist_ok=True)
setup_logging()


def _log_vram(label: str) -> None:
    try:
        if torch.cuda.is_available():
            alloc   = torch.cuda.memory_allocated() / 1e6
            reserved = torch.cuda.memory_reserved() / 1e6
            logger.info(f"  [VRAM] {label}: allocated={alloc:.0f} MB, reserved={reserved:.0f} MB")
    except Exception:
        pass


@asynccontextmanager
async def lifespan(app: FastAPI):

    t_start = time.time()
    logger.info("=" * 55)
    logger.info("  Research Paper AI — Starting up")
    logger.info("=" * 55)

    # Step 1: MongoDB
    await connect_to_mongo()
    logger.info("✅ [1/4] MongoDB connected")

    # Step 2: Embedding model (local)
    try:
        from app.services.embedding_service import embedding_service

        device_label = embedding_service.device.upper()
        logger.info(f"⏳ [2/5] Loading embedding model ({device_label})...")
        embedding_service.get_model()
        _log_vram("after embedding")
        dim = embedding_service.model.get_sentence_embedding_dimension()
        logger.info(
            f"✅ [2/5] Embedding loaded | model={settings.embedding_model} "
            f"| device={embedding_service.device} | dim={dim}"
        )
    except Exception as e:
        logger.error(f"❌ [2/5] Embedding model failed: {e}")

    # Step 3: LLM provider connectivity check
    try:
        logger.info("⏳ [3/5] Checking LLM providers (Groq → Gemini → OpenRouter)...")
        from app.services.llm_service import llm_service
        ping_results = await llm_service.ping_all()
        for name, ok in ping_results.items():
            if ok:
                logger.info(f"  ✅ {name}: connected")
            elif llm_service.get_provider_status()[name]["configured"]:
                logger.warning(f"  ❌ {name}: configured but ping failed")
            else:
                logger.info(f"  — {name}: not configured")
        if any(ping_results.values()):
            order = llm_service.get_provider_order()
            healthy = sum(1 for ok in ping_results.values() if ok)
            logger.info(f"✅ [3/5] LLM ready | fallback order: {' → '.join(order)}")
            if healthy < 2:
                logger.warning(
                    f"⚠️ [3/5] Only {healthy} LLM provider(s) healthy — "
                    f"fallback chain is limited"
                )
        else:
            logger.warning("❌ [3/5] No LLM providers available")
    except Exception as e:
        logger.error(f"❌ [3/5] LLM provider check failed: {e}")
        logger.warning("   Summarization and RAG will use extractive fallback only")

    # Step 4: FAISS index
    try:
        logger.info("⏳ [4/5] Checking FAISS index...")
        from app.services.recommendation_service import recommendation_service
        await recommendation_service.ensure_index_ready()
        logger.info(
            f"✅ [4/5] FAISS index ready | "
            f"{len(recommendation_service.paper_ids)} papers indexed"
        )
    except Exception as e:
        logger.error(f"❌ [4/5] FAISS index check failed: {e}")

    # Step 5: Preload lazy ML models (reranker, NLI) so first request doesn't download
    try:
        logger.info("⏳ [5/5] Preloading reranker + faithfulness models...")
        from app.services.recommendation_service import recommendation_service
        from app.services.cache_service import cache_service

        recommendation_service._get_reranker()
        cache_service._get_nli_pipeline()
        logger.info("✅ [5/5] Auxiliary models ready (cached on disk after first run)")
    except Exception as e:
        logger.warning(f"⚠️ [5/5] Auxiliary model preload skipped: {e}")

    elapsed = time.time() - t_start
    logger.info("=" * 55)
    logger.info(f"  ✅ Startup complete in {elapsed:.1f}s")
    logger.info(f"  API docs: http://{settings.api_host}:{settings.api_port}/docs")
    logger.info(f"  Status:   http://{settings.api_host}:{settings.api_port}/api/v1/status")
    logger.info("=" * 55)

    yield

    logger.info("Shutting down Research Paper AI...")
    await close_mongo_connection()
    logger.info("✅ Shutdown complete")


# ── FastAPI app ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="Research Paper AI",
    description=(
        "AI-powered research paper assistant:\n"
        "- 🔍 arXiv paper search & storage\n"
        "- 📝 RAG summarization (multi-provider: Groq → Gemini → OpenRouter)\n"
        "- 🎯 Semantic recommendations (FAISS + RRF + MMR)\n"
        "- 🤖 Chunk-grounded RAG Q&A (multi-provider fallback + extractive fallback)\n"
        "- 👤 Auth, collections, and Markdown export"
    ),
    version="5.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix="/api/v1")


# ── Health endpoints ──────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
async def root():
    return {
        "message": "Research Paper AI API",
        "version": "5.0.0",
        "docs": "/docs",
        "endpoints": {
            "papers":      "/api/v1/papers",
            "summarize":   "/api/v1/summarize",
            "recommend":   "/api/v1/recommend",
            "rag":         "/api/v1/rag",
            "auth":        "/api/v1/auth",
            "collections": "/api/v1/collections",
            "status":      "/api/v1/status",
        },
    }


@app.get("/health", tags=["Health"])
async def health_check():
    return {"status": "healthy", "version": "5.0.0"}


@app.get("/api/v1/status", tags=["Health"])
async def system_status():
    """Full system readiness check."""
    from app.services.embedding_service import embedding_service
    from app.services.recommendation_service import recommendation_service
    from app.database import get_database

    from app.services.llm_service import llm_service

    # Model states
    embedding_loaded = embedding_service.model is not None
    llm_configured = llm_service.configured
    llm_ping = await llm_service.ping_all()
    llm_providers = llm_service.get_provider_status()
    for name in llm_providers:
        llm_providers[name]["healthy"] = llm_ping.get(name, False)

    # Paper counts
    try:
        db = get_database()
        db_paper_count = await db.papers.count_documents({})
    except Exception:
        db_paper_count = -1

    indexed_paper_count = len(recommendation_service.paper_ids)
    index_healthy       = indexed_paper_count > 0

    # GPU memory
    gpu_info = {"available": False}
    try:
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gpu_info = {
                "available":    True,
                "name":         props.name,
                "total_mb":     round(props.total_memory / 1e6),
                "allocated_mb": round(torch.cuda.memory_allocated() / 1e6),
                "reserved_mb":  round(torch.cuda.memory_reserved() / 1e6),
                "free_mb":      round((props.total_memory - torch.cuda.memory_reserved()) / 1e6),
            }
    except Exception:
        pass

    ready = embedding_loaded and llm_configured and index_healthy
    auth_configured = bool(settings.jwt_secret and settings.jwt_secret != "change-me-in-production-use-env-var")

    return {
        "ready_for_demo": ready,
        "version": "5.0.0",
        "auth_configured": auth_configured,
        "models": {
            "embedding": {
                "loaded": embedding_loaded,
                "model":  settings.embedding_model,
                "device": getattr(embedding_service, "device", "unknown"),
                "type":   "local",
            },
            "summarization": {
                "loaded": llm_configured,
                "provider_order": llm_service.get_provider_order(),
                "providers": llm_providers,
                "type": "api",
            },
            "rag": {
                "loaded": llm_configured,
                "provider_order": llm_service.get_provider_order(),
                "providers": llm_providers,
                "type": "api",
            },
        },
        "index": {
            "indexed_papers": indexed_paper_count,
            "db_papers":      db_paper_count,
            "healthy":        index_healthy,
            "tfidf_ready":    recommendation_service.tfidf_vectorizer is not None,
        },
        "gpu": gpu_info,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.api_reload,
    )