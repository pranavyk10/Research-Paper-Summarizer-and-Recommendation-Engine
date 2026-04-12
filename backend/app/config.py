# backend/app/config.py
import torch
from pydantic_settings import BaseSettings
from functools import lru_cache


def _detect_device() -> str:
    """Auto-detect best available device at import time."""
    if torch.cuda.is_available():
        vram_mb = torch.cuda.get_device_properties(0).total_memory / 1024 / 1024
        if vram_mb >= 2048:  # at least 2GB VRAM to be useful
            return "cuda"
    return "cpu"


class Settings(BaseSettings):

    # ── MongoDB ───────────────────────────────────────────────────────────────
    mongodb_url: str = "mongodb://localhost:27017"
    database_name: str = "research_papers_db"

    # ── API ───────────────────────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_reload: bool = True

    # ── Models ────────────────────────────────────────────────────────────────
    # FIXED (was "sshleifer/distilbart-cnn-12-6" — a news model that hallucinates
    # on scientific text). bart-large-cnn was already downloaded by
    # download_models.py but never used due to this config bug.
    summarization_model: str = "facebook/bart-large-cnn"

    # UPGRADED: allenai/specter2_base is purpose-built for scientific paper
    # retrieval, trained on citation graphs from Semantic Scholar.
    # Same 768-dim output as all-mpnet-base-v2 → zero index schema changes.
    embedding_model: str = "allenai/specter2_base"

    # UPGRADED: flan-t5-large (780M) vs flan-t5-base (250M).
    # Large fits in ~3GB VRAM with fp16 and gives far better grounded QA.
    rag_llm_model: str = "google/flan-t5-large"

    # ── Dimensions & Paths ────────────────────────────────────────────────────
    embedding_dimension: int = 768   # specter2_base and all-mpnet-base-v2 both 768
    faiss_index_path: str = "./data/faiss/index_papers.index"  # cleaner path
    models_dir: str = "./data/models"   # explicit local model cache dir

    # ── GPU / Device Config ───────────────────────────────────────────────────
    # 'device' is the primary compute device — auto-detected at startup.
    # Override in .env if needed: DEVICE=cpu
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Embedding runs on GPU (SPECTER2_base = ~200MB, fits easily in 4GB VRAM).
    embedding_device: str = "cuda" if torch.cuda.is_available() else "cpu"
    # Batch size on GPU can be 64; on CPU keep it at 16 to avoid OOM.
    embedding_batch_size: int = 64 if torch.cuda.is_available() else 16

    # BART-large is 1.6GB — too large to share 4GB VRAM with flan-t5-large.
    # Run on CPU with dynamic int8 quantization (still reasonably fast).
    summarization_device: str = "cpu"

    # flan-t5-large in fp16 = ~1.5GB VRAM, fits on RTX 3050 4GB.
    rag_device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # ── arXiv ─────────────────────────────────────────────────────────────────
    arxiv_max_results: int = 100

    # ── Cache ─────────────────────────────────────────────────────────────────
    # TTL for arXiv search result cache in MongoDB (seconds). 3600 = 1 hour.
    cache_ttl_seconds: int = 3600

    # ── Summarization ─────────────────────────────────────────────────────────
    max_summary_length: int = 150
    min_summary_length: int = 50

    # ── RAG ───────────────────────────────────────────────────────────────────
    rag_top_k: int = 5
    rag_max_new_tokens: int = 512   # increased from 256; larger model warrants more

    # ── Recommendation Engine ─────────────────────────────────────────────────
    rec_candidate_pool: int = 100   # FAISS retrieval pool size
    rec_rrf_k: int = 60             # RRF constant (Cormack 2009 standard)
    rec_recency_boost: float = 0.06 # max recency score boost
    rec_mmr_lambda: float = 0.65    # default MMR lambda (0=diversity, 1=relevance)

    # ── Logging ───────────────────────────────────────────────────────────────
    log_level: str = "INFO"

    class Config:
        env_file = ".env"
        case_sensitive = False


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()