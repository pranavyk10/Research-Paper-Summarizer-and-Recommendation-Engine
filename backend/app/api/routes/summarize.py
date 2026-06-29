from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, Depends
from app.models.schemas import (
    SummarizeRequest,
    SummarizeResponse,
    SummarizeFullRequest,
    SummarizeFullResponse,
    RAGFollowUpRequest,
    RAGFollowUpResponse,
    UserSummaryHistoryItem,
)
from app.services.summarization_service import summarization_service
from app.services.rag_service import rag_service
from app.services.auth_service import auth_service
from app.database import get_database
from app.utils.deps import get_current_user, get_optional_user
from loguru import logger

router = APIRouter(prefix="/summarize", tags=["Summarization"])


def _cache_key(max_words: int, mode: str) -> str:
    return f"summary_full_{max_words}_{mode}"


@router.post("/", response_model=SummarizeResponse)
async def summarize_text(request: SummarizeRequest):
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


@router.post("/full", response_model=SummarizeFullResponse)
async def summarize_paper_full(
    request: SummarizeFullRequest,
    user: dict = Depends(get_optional_user),
):
    try:
        if request.operation in ("shorten", "lengthen") and not request.existing_summary:
            raise HTTPException(
                status_code=400,
                detail="existing_summary is required for shorten/lengthen operations",
            )

        db = get_database()
        paper = await db.papers.find_one({"arxiv_id": request.arxiv_id})
        if not paper:
            raise HTTPException(
                status_code=404,
                detail=f"Paper '{request.arxiv_id}' not found. Search for it first.",
            )

        cache_key = _cache_key(request.max_words, request.mode)
        force = request.force_refresh or request.operation == "regenerate"

        if not force and request.operation == "generate" and paper.get(cache_key):
            return SummarizeFullResponse(
                success=True,
                cached=True,
                arxiv_id=request.arxiv_id,
                summary=paper[cache_key],
                max_words=request.max_words,
                mode=request.mode,
                operation=request.operation,
                source=paper.get(f"{cache_key}_source", "unknown"),
                original_length=0,
                summary_length=len(paper[cache_key].split()),
                faithfulness_score=paper.get(f"{cache_key}_faithfulness_score"),
                faithfulness_label=paper.get(f"{cache_key}_faithfulness_label"),
                chunks_used=paper.get(f"{cache_key}_chunks_used", 0),
            )

        result = await summarization_service.summarize_full_paper(
            arxiv_id=request.arxiv_id,
            pdf_url=paper.get("pdf_url", ""),
            abstract=paper.get("abstract", ""),
            max_words=request.max_words,
            mode=request.mode,
            operation=request.operation,
            existing_summary=request.existing_summary,
            force_refresh=force,
        )

        if request.operation in ("generate", "regenerate"):
            await db.papers.update_one(
                {"arxiv_id": request.arxiv_id},
                {"$set": {
                    cache_key: result["summary"],
                    f"{cache_key}_source": result.get("source", "unknown"),
                    f"{cache_key}_mode": request.mode,
                    f"{cache_key}_faithfulness_score": result.get("faithfulness_score"),
                    f"{cache_key}_faithfulness_label": result.get("faithfulness_label"),
                    f"{cache_key}_chunks_used": result.get("chunks_used", 0),
                }},
            )

        if user:
            await db.user_summaries.insert_one({
                "user_id": user["id"],
                "arxiv_id": request.arxiv_id,
                "summary": result["summary"],
                "mode": request.mode,
                "max_words": request.max_words,
                "operation": request.operation,
                "faithfulness_score": result.get("faithfulness_score"),
                "faithfulness_label": result.get("faithfulness_label"),
                "created_at": datetime.now(timezone.utc),
            })
            await auth_service.increment_summary_count(user["id"])

        return SummarizeFullResponse(
            success=True,
            cached=False,
            arxiv_id=request.arxiv_id,
            summary=result["summary"],
            original_length=result.get("original_length", 0),
            summary_length=result.get("summary_length", 0),
            max_words=request.max_words,
            mode=request.mode,
            operation=request.operation,
            source=result.get("source", "unknown"),
            faithfulness_score=result.get("faithfulness_score"),
            faithfulness_label=result.get("faithfulness_label"),
            chunks_used=result.get("chunks_used", 0),
            model=result.get("model"),
            provider=result.get("provider"),
            degraded=result.get("degraded", False),
            fallback_reason=result.get("fallback_reason"),
            llm_attempts=result.get("llm_attempts", []),
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"summarize_paper_full error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/history/{arxiv_id}", response_model=dict)
async def get_summary_history(
    arxiv_id: str,
    user: dict = Depends(get_current_user),
):
    try:
        db = get_database()
        cursor = db.user_summaries.find(
            {"user_id": user["id"], "arxiv_id": arxiv_id}
        ).sort("created_at", -1)
        items = await cursor.to_list(length=50)
        history = [
            UserSummaryHistoryItem(
                summary=i["summary"],
                mode=i.get("mode", "overview"),
                max_words=i.get("max_words", 200),
                operation=i.get("operation", "generate"),
                faithfulness_score=i.get("faithfulness_score"),
                faithfulness_label=i.get("faithfulness_label"),
                created_at=i["created_at"],
            ).model_dump()
            for i in items
        ]
        return {"success": True, "arxiv_id": arxiv_id, "history": history}
    except Exception as e:
        logger.error(f"get_summary_history error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/followup", response_model=RAGFollowUpResponse)
async def paper_followup_qa(request: RAGFollowUpRequest):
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


@router.post("/batch", response_model=dict)
async def summarize_batch(arxiv_ids: list[str]):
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
                    "cached": True, "summary": paper["summary"],
                })
                continue
            result = await summarization_service.summarize(paper["abstract"])
            await db.papers.update_one(
                {"arxiv_id": arxiv_id},
                {"$set": {"summary": result["summary"]}},
            )
            results.append({"arxiv_id": arxiv_id, "success": True, "cached": False, **result})
        return {"success": True, "results": results}
    except Exception as e:
        logger.error(f"summarize_batch error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/paper/{arxiv_id}", response_model=dict)
async def summarize_paper_abstract(arxiv_id: str):
    try:
        db = get_database()
        paper = await db.papers.find_one({"arxiv_id": arxiv_id})
        if not paper:
            raise HTTPException(status_code=404, detail=f"Paper '{arxiv_id}' not found.")
        if paper.get("summary"):
            return {
                "success": True, "cached": True,
                "arxiv_id": arxiv_id, "summary": paper["summary"],
            }
        result = await summarization_service.summarize(paper["abstract"])
        await db.papers.update_one(
            {"arxiv_id": arxiv_id},
            {"$set": {"summary": result["summary"]}},
        )
        return {"success": True, "cached": False, "arxiv_id": arxiv_id, **result}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"summarize_paper_abstract error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
