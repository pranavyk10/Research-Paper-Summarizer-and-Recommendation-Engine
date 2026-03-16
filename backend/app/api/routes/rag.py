from fastapi import APIRouter, HTTPException
from app.models.schemas import RAGQuery, RAGResponse, RAGSourceDocument
from app.services.rag_service import rag_service
from loguru import logger

router = APIRouter(prefix="/rag", tags=["RAG"])


@router.post("/ask", response_model=RAGResponse)
async def ask_question(request: RAGQuery):
    """
    Ask a question about research papers using RAG.

    Steps internally:
    1. Embeds your question
    2. Retrieves top-k relevant papers from FAISS
    3. Builds a context prompt from those papers
    4. Generates an answer using google/flan-t5-base (free, local)
    5. Returns answer + source papers used

    Requires papers to be indexed first via POST /papers/search
    """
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
    """Check if RAG LLM is loaded and ready."""
    return {
        "success": True,
        "llm_loaded": rag_service._model is not None,
        "model": "google/flan-t5-base",
        "note": "Model loads on first /ask request (lazy loading)",
    }
