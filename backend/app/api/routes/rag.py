from fastapi import APIRouter, HTTPException
from app.models.schemas import RAGQuery, RAGResponse, RAGSourceDocument
from app.services.rag_service import rag_service
from app.services.llm_service import llm_service
from app.config import settings
from loguru import logger

router = APIRouter(prefix="/rag", tags=["RAG"])


@router.post("/ask", response_model=RAGResponse)
async def ask_question(request: RAGQuery):
    """Multi-paper RAG Q&A over indexed corpus."""
    try:
        result = await rag_service.answer(
            question=request.question,
            top_k=request.top_k,
            filters=request.filters,
        )
        sources = [RAGSourceDocument(**s) for s in result["sources"]]
        return RAGResponse(
            question=result["question"],
            answer=result["answer"],
            sources=sources,
            model_used=result["model_used"],
        )
    except Exception as e:
        logger.error(f"RAG ask error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/health", response_model=dict)
async def rag_health():
    return {
        "success": True,
        "llm_configured": llm_service.configured,
        "model": settings.groq_rag_model,
        "provider": "groq",
    }
