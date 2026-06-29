from fastapi import APIRouter, HTTPException
from app.models.schemas import RAGQuery, RAGResponse, RAGSourceDocument
from app.services.rag_service import rag_service
from app.services.llm_service import llm_service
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
            provider_used=result.get("provider_used"),
            degraded=result.get("degraded", False),
            fallback_reason=result.get("fallback_reason"),
            llm_attempts=result.get("llm_attempts", []),
        )
    except Exception as e:
        logger.error(f"RAG ask error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/health", response_model=dict)
async def rag_health():
    ping = await llm_service.ping_all()
    providers = llm_service.get_provider_status()
    healthy_count = 0
    for name in providers:
        providers[name]["healthy"] = ping.get(name, False)
        if providers[name]["healthy"]:
            healthy_count += 1
    return {
        "success": True,
        "llm_configured": llm_service.configured,
        "healthy_provider_count": healthy_count,
        "provider_order": llm_service.get_provider_order(),
        "providers": providers,
    }
