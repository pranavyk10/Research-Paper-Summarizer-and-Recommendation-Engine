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


# ─── Summarization ────────────────────────────────────────────────────────────

class SummarizeRequest(BaseModel):
    text: str
    max_length: int = Field(default=150, ge=50, le=600)
    min_length: int = Field(default=50, ge=30, le=200)


class SummarizeResponse(BaseModel):
    summary: str
    original_length: int
    summary_length: int


class SummarizeFullRequest(BaseModel):
    """Request for full-paper summarization with user-controlled length."""
    arxiv_id: str
    max_words: int = Field(
        default=200,
        ge=100,
        le=500,
        description="Target summary length in words (100–500)"
    )
    force_refresh: bool = Field(
        default=False,
        description="Regenerate even if cached summary exists"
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
