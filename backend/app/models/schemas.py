# backend/app/models/schemas.py
from pydantic import BaseModel, Field, field_validator, ConfigDict
from typing import List, Optional, Any
from datetime import datetime


# ─── Paper Models ─────────────────────────────────────────────────────────────

class PaperBase(BaseModel):
    arxiv_id: str
    title: str
    authors: List[str]
    abstract: str
    categories: List[str]
    published: str
    pdf_url: str


class PaperCreate(PaperBase):
    pass


class PaperInDB(PaperBase):
    model_config = ConfigDict(populate_by_name=True, arbitrary_types_allowed=True)
    summary: Optional[str] = None
    embedding: Optional[List[float]] = None
    inserted_at: datetime = Field(default_factory=datetime.utcnow)


class PaperResponse(PaperBase):
    model_config = ConfigDict(populate_by_name=True)
    id: Optional[str] = Field(default=None, alias="_id")
    summary: Optional[str] = None
    inserted_at: Optional[datetime] = None

    @field_validator("id", mode="before")
    @classmethod
    def coerce_object_id(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        return str(v)


# ─── Search ───────────────────────────────────────────────────────────────────

class SearchQuery(BaseModel):
    query: str
    max_results: int = Field(default=20, ge=1, le=100)
    category: Optional[str] = None
    # NEW: set to False to force a live arXiv fetch and bypass the cache.
    # Defaults to True so repeated searches return instantly from MongoDB cache.
    use_cache: bool = Field(
        default=True,
        description="Use cached results if available (bypasses live arXiv call)"
    )


# ─── Indexing Status ──────────────────────────────────────────────────────────
# NEW: returned by POST /papers/search to tell the frontend that embedding
# is happening in the background so it doesn't need to wait.

class IndexingStatus(BaseModel):
    status: str = Field(
        description="One of: 'queued', 'done', 'failed', 'cached'"
    )
    paper_count: int = Field(
        description="Number of papers queued or successfully indexed"
    )
    failed_ids: List[str] = Field(
        default_factory=list,
        description="arXiv IDs that failed to embed (populated only on status='failed')"
    )


# ─── Summarization ────────────────────────────────────────────────────────────

class SummarizeRequest(BaseModel):
    text: str
    max_length: int = Field(default=150, ge=50, le=600)
    min_length: int = Field(default=50, ge=30, le=200)


class SummarizeResponse(BaseModel):
    summary: str
    original_length: int
    summary_length: int
    # NEW: NLI entailment score (0.0–1.0) — how well the summary is supported
    # by the source text. Computed by nli-deberta-v3-small. None if skipped.
    faithfulness_score: Optional[float] = Field(
        default=None,
        description="NLI entailment score: 1.0 = fully grounded, 0.0 = unsupported"
    )
    # NEW: Human-readable label derived from faithfulness_score.
    # "High" (>=0.75), "Medium" (0.55–0.74), "Low" (<0.55)
    faithfulness_label: Optional[str] = Field(
        default=None,
        description="High / Medium / Low — based on faithfulness_score"
    )


class SummarizeFullRequest(BaseModel):
    """Request for full-paper summarization with user-controlled length."""
    arxiv_id: str
    # CHANGED: ceiling raised from 500 → 600 to give room for detailed summaries
    max_words: int = Field(
        default=200,
        ge=100,
        le=600,
        description="Target summary length in words (100–600)"
    )
    force_refresh: bool = Field(
        default=False,
        description="Regenerate even if a cached summary exists"
    )


# ─── Recommendation ───────────────────────────────────────────────────────────

class RecommendRequest(BaseModel):
    paper_id: Optional[str] = None
    query: Optional[str] = None
    k: int = Field(default=10, ge=1, le=50)
    filters: Optional[dict] = None


class RecommendationItem(BaseModel):
    paper_id: str
    score: float
    rank: int
    paper: Optional[dict] = None


class RecommendResponse(BaseModel):
    recommendations: List[RecommendationItem]
    query_info: dict


# ─── RAG Follow-Up Q&A (scoped to a summarized paper) ────────────────────────

class RAGFollowUpRequest(BaseModel):
    """Ask a follow-up question grounded in a specific paper's content."""
    arxiv_id: str
    question: str
    summary_context: Optional[str] = Field(
        default=None,
        description="Pass the summary text directly to avoid a DB round-trip"
    )


class RAGFollowUpResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    arxiv_id: str
    question: str
    answer: str
    model_used: str


# ─── RAG (general, kept for API completeness) ─────────────────────────────────

class RAGQuery(BaseModel):
    question: str
    top_k: int = Field(default=5, ge=1, le=20)
    filters: Optional[dict] = None


class RAGSourceDocument(BaseModel):
    arxiv_id: str
    title: str
    abstract: str
    score: float
    rank: int


class RAGResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    question: str
    answer: str
    sources: List[RAGSourceDocument]
    model_used: str