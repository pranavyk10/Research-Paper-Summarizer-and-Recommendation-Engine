from fastapi import APIRouter, HTTPException
from app.models.schemas import (
    SummarizeRequest,
    SummarizeResponse,
    SummarizeFullRequest,
    RAGFollowUpRequest,
    RAGFollowUpResponse,
)
from app.services.summarization_service import summarization_service
from app.services.rag_service import rag_service
from app.database import get_database
from loguru import logger

router = APIRouter(prefix="/summarize", tags=["Summarization"])


# ── POST /summarize/ — raw text ───────────────────────────────────────────────
@router.post("/", response_model=SummarizeResponse)
async def summarize_text(request: SummarizeRequest):
    """Summarize any raw text."""
    try:
        result = await summarization_service.summarize(
            request.text,
            max_length=request.max_length,
            min_length=request.min_length,
        )
        return SummarizeResponse(**result)
    except Exception as e:
        logger.error(f"summarize_text error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ── POST /summarize/full — full paper by ID ───────────────────────────────────
# MUST be defined BEFORE /paper/{arxiv_id} to avoid route shadowing
@router.post("/full", response_model=dict)
async def summarize_paper_full(request: SummarizeFullRequest):
    """
    Full-paper summarization with user-controlled length (100–500 words).
    Fetches HTML version from arXiv. Falls back to abstract if unavailable.
    """
    try:
        db = get_database()
        paper = await db.papers.find_one({"arxiv_id": request.arxiv_id})
        if not paper:
            raise HTTPException(
                status_code=404,
                detail=f"Paper '{request.arxiv_id}' not found in database. "
                       f"Search for it first using /papers/search."
            )

        cache_key = f"summary_full_{request.max_words}"

        if not request.force_refresh and paper.get(cache_key):
            return {
                "success": True,
                "cached": True,
                "arxiv_id": request.arxiv_id,
                "summary": paper[cache_key],
                "max_words": request.max_words,
                "source": paper.get(f"{cache_key}_source", "unknown"),
                "original_length": 0,
                "summary_length": len(paper[cache_key].split()),
            }

        result = await summarization_service.summarize_full_paper(
            arxiv_id=request.arxiv_id,
            pdf_url=paper.get("pdf_url", ""),
            abstract=paper.get("abstract", ""),
            max_words=request.max_words,
        )

        await db.papers.update_one(
            {"arxiv_id": request.arxiv_id},
            {"$set": {
                cache_key: result["summary"],
                f"{cache_key}_source": result.get("source", "unknown"),
            }},
        )

        return {
            "success": True,
            "cached": False,
            "arxiv_id": request.arxiv_id,
            "summary": result["summary"],
            "original_length": result.get("original_length", 0),
            "summary_length": result.get("summary_length", 0),
            "max_words": request.max_words,
            "source": result.get("source", "unknown"),
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"summarize_paper_full error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ── POST /summarize/followup — RAG Q&A on a paper ────────────────────────────
# MUST be defined BEFORE /paper/{arxiv_id}
@router.post("/followup", response_model=RAGFollowUpResponse)
async def paper_followup_qa(request: RAGFollowUpRequest):
    """
    Ask a follow-up question about a specific paper.
    Grounded strictly in the paper's summary + abstract.
    """
    try:
        result = await rag_service.answer_followup(
            arxiv_id=request.arxiv_id,
            question=request.question,
            summary_context=request.summary_context,
        )
        return RAGFollowUpResponse(**result)
    except Exception as e:
        logger.error(f"paper_followup_qa error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ── POST /summarize/batch ─────────────────────────────────────────────────────
@router.post("/batch", response_model=dict)
async def summarize_batch(arxiv_ids: list[str]):
    """Summarize abstracts for multiple papers."""
    try:
        db = get_database()
        results = []
        for arxiv_id in arxiv_ids:
            paper = await db.papers.find_one({"arxiv_id": arxiv_id})
            if not paper:
                results.append({"arxiv_id": arxiv_id, "success": False, "error": "Not found"})
                continue
            if paper.get("summary"):
                results.append({
                    "arxiv_id": arxiv_id, "success": True,
                    "cached": True, "summary": paper["summary"]
                })
                continue
            result = await summarization_service.summarize(paper["abstract"])
            await db.papers.update_one(
                {"arxiv_id": arxiv_id},
                {"$set": {"summary": result["summary"]}}
            )
            results.append({"arxiv_id": arxiv_id, "success": True, "cached": False, **result})
        return {"success": True, "results": results}
    except Exception as e:
        logger.error(f"summarize_batch error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ── GET /summarize/paper/{arxiv_id} — quick abstract summary ─────────────────
# MUST be LAST — catches all /paper/{anything} only after above routes checked
@router.post("/paper/{arxiv_id}", response_model=dict)
async def summarize_paper_abstract(arxiv_id: str):
    """Quick abstract summary for a paper (cached)."""
    try:
        db = get_database()
        paper = await db.papers.find_one({"arxiv_id": arxiv_id})
        if not paper:
            raise HTTPException(
                status_code=404,
                detail=f"Paper '{arxiv_id}' not found. Search for it first."
            )
        if paper.get("summary"):
            return {
                "success": True, "cached": True,
                "arxiv_id": arxiv_id, "summary": paper["summary"],
            }
        result = await summarization_service.summarize(paper["abstract"])
        await db.papers.update_one(
            {"arxiv_id": arxiv_id},
            {"$set": {"summary": result["summary"]}}
        )
        return {"success": True, "cached": False, "arxiv_id": arxiv_id, **result}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"summarize_paper_abstract error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
