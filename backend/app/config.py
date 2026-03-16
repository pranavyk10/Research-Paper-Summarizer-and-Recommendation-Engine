from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # MongoDB
    mongodb_url: str = "mongodb://localhost:27017"
    database_name: str = "research_papers_db"

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_reload: bool = True

    # Models
    summarization_model: str = "facebook/bart-large-cnn"

    # Change 1: all-mpnet-base-v2 — 768-dim, best for paper retrieval
    # Outperforms MiniLM, SPECTER, SciBERT in 7/9 SciRepEval benchmarks
    embedding_model: str = "all-mpnet-base-v2"
    rag_llm_model: str = "google/flan-t5-base"

    # Change 1: Update dimension to 768 (mpnet output size)
    faiss_index_path: str = "./data/faiss_index/papers.index"
    embedding_dimension: int = 768

    # arXiv
    arxiv_max_results: int = 100

    # Summarization
    max_summary_length: int = 150
    min_summary_length: int = 50

    # RAG
    rag_top_k: int = 5
    rag_max_new_tokens: int = 256

    # Recommendation engine tuning
    rec_candidate_pool: int = 100   # FAISS retrieval pool size
    rec_rrf_k: int = 60             # RRF constant (higher = less penalty for low ranks)
    rec_recency_boost: float = 0.06 # Max recency score boost
    rec_mmr_lambda: float = 0.65    # Default MMR lambda

    # Logging
    log_level: str = "INFO"

    class Config:
        env_file = ".env"
        case_sensitive = False


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
