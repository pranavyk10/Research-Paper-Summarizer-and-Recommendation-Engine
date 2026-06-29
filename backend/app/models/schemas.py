# backend/app/models/schemas.py
from pydantic import BaseModel, Field, field_validator, ConfigDict
from typing import List, Optional, Any, Literal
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
    index_status: Optional[str] = None
    chunk_count: Optional[int] = None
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
    author: Optional[str] = None
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    sort_by: Literal["relevance", "submitted_date"] = "submitted_date"
    use_cache: bool = Field(default=True)


# ─── Indexing ─────────────────────────────────────────────────────────────────

class IndexingStatus(BaseModel):
    status: str
    paper_count: int
    failed_ids: List[str] = Field(default_factory=list)


class IndexStatusResponse(BaseModel):
    arxiv_id: str
    index_status: str
    chunk_count: int
    indexed_at: Optional[datetime] = None


class IndexPaperResponse(BaseModel):
    success: bool
    arxiv_id: str
    status: str
    chunk_count: int
    source: str
    message: str = ""


# ─── Summarization ────────────────────────────────────────────────────────────

class SummarizeRequest(BaseModel):
    text: str
    max_length: int = Field(default=150, ge=50, le=800)
    min_length: int = Field(default=50, ge=30, le=200)


class SummarizeResponse(BaseModel):
    summary: str
    original_length: int
    summary_length: int
    faithfulness_score: Optional[float] = None
    faithfulness_label: Optional[str] = None
    source: Optional[str] = None
    model: Optional[str] = None
    degraded: bool = False
    fallback_reason: Optional[str] = None
    llm_attempts: List[dict] = Field(default_factory=list)


class SummarizeFullRequest(BaseModel):
    arxiv_id: str
    max_words: int = Field(default=200, ge=100, le=800)
    mode: Literal["overview", "methodology", "results", "limitations"] = "overview"
    operation: Literal["generate", "regenerate", "shorten", "lengthen"] = "generate"
    existing_summary: Optional[str] = None
    force_refresh: bool = False


class SummarizeFullResponse(BaseModel):
    success: bool
    cached: bool
    arxiv_id: str
    summary: str
    max_words: int
    mode: str
    operation: str
    source: str
    original_length: int
    summary_length: int
    faithfulness_score: Optional[float] = None
    faithfulness_label: Optional[str] = None
    chunks_used: int = 0
    model: Optional[str] = None
    provider: Optional[str] = None
    degraded: bool = False
    fallback_reason: Optional[str] = None
    llm_attempts: List[dict] = Field(default_factory=list)


class UserSummaryHistoryItem(BaseModel):
    summary: str
    mode: str
    max_words: int
    operation: str
    faithfulness_score: Optional[float] = None
    faithfulness_label: Optional[str] = None
    created_at: datetime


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


# ─── RAG ──────────────────────────────────────────────────────────────────────

class RAGFollowUpRequest(BaseModel):
    arxiv_id: str
    question: str
    summary_context: Optional[str] = None


class RAGFollowUpResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    arxiv_id: str
    question: str
    answer: str
    model_used: str
    provider_used: Optional[str] = None
    title: Optional[str] = None
    degraded: bool = False
    fallback_reason: Optional[str] = None
    llm_attempts: List[dict] = Field(default_factory=list)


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
    provider_used: Optional[str] = None
    degraded: bool = False
    fallback_reason: Optional[str] = None
    llm_attempts: List[dict] = Field(default_factory=list)


# ─── Auth ─────────────────────────────────────────────────────────────────────

class UserCreate(BaseModel):
    email: str
    password: str = Field(min_length=6)


class UserLogin(BaseModel):
    email: str
    password: str


class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str = Field(min_length=6)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class UserProfile(BaseModel):
    id: str
    email: str
    created_at: datetime
    summary_count: int = 0
    papers_saved_count: int = 0


# ─── Collections ──────────────────────────────────────────────────────────────

class CollectionCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)


class CollectionResponse(BaseModel):
    name: str
    paper_count: int
    created_at: datetime
    updated_at: datetime


class CollectionPaperItem(BaseModel):
    arxiv_id: str
    paper: Optional[dict] = None


class CollectionDetailResponse(BaseModel):
    name: str
    papers: List[CollectionPaperItem]
    paper_count: int


class ExportResponse(BaseModel):
    name: str
    format: str = "markdown"
    content: str
