from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):

    # MongoDB
    mongodb_url:    str = "mongodb://localhost:27017"
    database_name:  str = "research_papers_db"

    # API
    api_host:   str  = "0.0.0.0"
    api_port:   int  = 8000
    api_reload: bool = True

    # Embedding (local — unchanged)
    embedding_model:      str = "all-mpnet-base-v2"
    embedding_device:     str = "cuda"
    embedding_dimension:  int = 768
    embedding_batch_size: int = 32

    # Groq API (primary LLM provider)
    groq_api_key:               str   = ""
    groq_summarization_model:   str   = "llama-3.3-70b-versatile"
    groq_rag_model:             str   = "llama-3.1-8b-instant"
    groq_max_tokens:            int   = 1024
    groq_temperature:           float = 0.3

    # Gemini API (secondary LLM provider)
    gemini_api_key:               str = ""
    gemini_summarization_model:   str = "gemini-2.0-flash"
    gemini_rag_model:             str = "gemini-2.0-flash"

    # OpenRouter API (tertiary LLM provider)
    openrouter_api_key:               str = ""
    openrouter_summarization_model:   str = "meta-llama/llama-3.3-70b-instruct:free"
    openrouter_rag_model:             str = "meta-llama/llama-3.2-3b-instruct:free"

    # Multi-provider fallback
    llm_provider_order: str = "groq,gemini,openrouter"
    llm_max_context_chars: int = 6000
    llm_context_shrink_ratios: str = "1.0,0.65,0.4,0.25,0.15"
    llm_min_context_chars: int = 1500
    llm_rate_limit_cooldown_sec: int = 60

    # Summarization output length
    max_summary_words:  int = 800
    min_summary_words:  int = 80
    max_summary_length: int = 800
    min_summary_length: int = 60

    # arXiv
    arxiv_max_results: int = 100

    # RAG
    rag_top_k:          int = 5
    rag_top_k_chunks:   int = 5
    groq_max_context_chars: int = 6000  # legacy alias; prefer llm_max_context_chars
    chunk_index_batch_size: int = 32
    rag_max_new_tokens: int = 512
    pdf_upload_dir: str = "./data/pdf_uploads"
    pdf_max_size_mb: int = 50
    rag_chunk_size: int = 800
    rag_chunk_overlap: int = 100
    # FAISS / Recommendation
    faiss_index_path:   str   = "./data/faiss_index/papers.index"
    rec_candidate_pool: int   = 100
    rec_rrf_k:          int   = 60
    rec_recency_boost:  float = 0.06
    rec_mmr_lambda:     float = 0.65

    # Cache (MongoDB TTL index)
    cache_ttl_seconds: int = 3600

    # Auth (JWT)
    jwt_secret: str = "change-me-in-production-use-env-var"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60 * 24 * 7  # 7 days

    # Logging
    log_level: str = "INFO"

    class Config:
        env_file = ".env"
        extra = "ignore"          # silently ignore unknown .env fields
        case_sensitive = False


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()