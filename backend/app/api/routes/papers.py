from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, Query
from typing import Optional

from app.models.schemas import SearchQuery, IndexPaperResponse, IndexStatusResponse
from app.services.arxiv_service import arxiv_service
from app.services.embedding_service import embedding_service
from app.services.recommendation_service import recommendation_service
from app.services.indexing_service import indexing_service
from app.database import get_database
from app.utils.helpers import clean_mongo_doc
from loguru import logger

router = APIRouter(prefix="/papers", tags=["Papers"])

SORT_MAP = {
    "published": ("published", -1),
    "-published": ("published", -1),
    "title": ("title", 1),
    "-title": ("title", -1),
}


def _extract_cached_summaries(paper: dict) -> list:
    summaries = []
    for key, val in paper.items():
        if key.startswith("summary_full_") and isinstance(val, str):
            suffix = key.replace("summary_full_", "")
            parts = suffix.rsplit("_", 1)
            if len(parts) == 2 and parts[1] in ("overview", "methodology", "results", "limitations"):
                max_words, mode = int(parts[0]), parts[1]
            else:
                try:
                    max_words, mode = int(suffix), paper.get(f"{key}_mode", "overview")
                except ValueError:
                    continue
            summaries.append({
                "max_words": max_words,
                "mode": mode,
                "summary": val,
            })
    return sorted(summaries, key=lambda x: (x["max_words"], x["mode"]))


@router.get("/", response_model=dict)
async def list_papers(
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    category: Optional[str] = None,
    sort_by: str = Query("-published", description="published, -published, title, -title"),
):
    try:
        db = get_database()
        query = {}
        if category:
            query["categories"] = category

        sort_field, sort_dir = SORT_MAP.get(sort_by, ("published", -1))
        papers = (
            await db.papers.find(query)
            .sort(sort_field, sort_dir)
            .skip(skip)
            .limit(limit)
            .to_list(length=limit)
        )
        papers = [clean_mongo_doc(p) for p in papers]
        total = await db.papers.count_documents(query)

        return {
            "success": True,
            "total": total,
            "skip": skip,
            "limit": limit,
            "sort_by": sort_by,
            "papers": papers,
        }
    except Exception as e:
        logger.error(f"list_papers error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/search", response_model=dict)
async def search_papers(query: SearchQuery):
    try:
        papers = await arxiv_service.search_papers(
            query.query,
            max_results=query.max_results,
            category=query.category,
            author=query.author,
            date_from=query.date_from,
            date_to=query.date_to,
            sort_by=query.sort_by,
            use_cache=query.use_cache,
        )

        db = get_database()
        stored_count = 0
        new_papers_for_index = []

        for paper in papers:
            paper_dict = paper.model_dump()
            try:
                embedding = await embedding_service.embed_paper(
                    paper.title, paper.abstract, categories=paper.categories
                )
                paper_dict["embedding"] = embedding
            except Exception as emb_err:
                logger.warning(f"Embedding failed for {paper.arxiv_id}: {emb_err}")
                paper_dict["embedding"] = None

            result = await db.papers.update_one(
                {"arxiv_id": paper.arxiv_id},
                {"$set": paper_dict},
                upsert=True,
            )

            if result.upserted_id or result.modified_count:
                stored_count += 1
                new_papers_for_index.append(paper_dict)

        if new_papers_for_index:
            try:
                await recommendation_service.add_papers_to_index(
                    new_papers_for_index, save=True
                )
            except Exception as idx_err:
                logger.warning(f"Index update failed (non-fatal): {idx_err}")

        logger.info(f"Stored {stored_count}/{len(papers)} papers")

        return {
            "success": True,
            "count": len(papers),
            "stored": stored_count,
            "papers": [clean_mongo_doc(p.model_dump()) for p in papers],
        }

    except Exception as e:
        logger.error(f"search_papers error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/{arxiv_id}/index", response_model=IndexPaperResponse)
async def index_paper(arxiv_id: str, force: bool = False):
    try:
        result = await indexing_service.index_paper(arxiv_id, force=force)
        return IndexPaperResponse(
            success=result.status != "failed",
            arxiv_id=result.arxiv_id,
            status=result.status,
            chunk_count=result.chunk_count,
            source=result.source,
            message=result.message,
        )
    except Exception as e:
        logger.error(f"index_paper error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{arxiv_id}/index-status", response_model=IndexStatusResponse)
async def get_index_status(arxiv_id: str):
    try:
        status = await indexing_service.get_index_status(arxiv_id)
        return IndexStatusResponse(**status)
    except Exception as e:
        logger.error(f"get_index_status error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{arxiv_id}", response_model=dict)
async def get_paper(
    arxiv_id: str,
    include_recommendations: bool = True,
    include_summaries: bool = True,
):
    try:
        db = get_database()
        paper = await db.papers.find_one({"arxiv_id": arxiv_id})

        if not paper:
            logger.info(f"Paper {arxiv_id} not in DB, fetching from arXiv")
            paper_data = await arxiv_service.get_paper_by_id(arxiv_id)
            if not paper_data:
                raise HTTPException(status_code=404, detail="Paper not found")
            paper_dict = paper_data.model_dump()
            await db.papers.insert_one(paper_dict)
            paper = paper_dict

        index_status = await indexing_service.get_index_status(arxiv_id)
        response = {
            "success": True,
            "paper": clean_mongo_doc(paper),
            "index_status": index_status["index_status"],
            "chunk_count": index_status["chunk_count"],
        }

        if include_summaries:
            response["cached_summaries"] = _extract_cached_summaries(paper)

        if include_recommendations:
            try:
                recs = await recommendation_service.recommend_by_paper(arxiv_id, k=5)
                for r in recs:
                    if r.get("paper"):
                        r["paper"] = clean_mongo_doc(r["paper"])
                response["recommendations_preview"] = recs
            except Exception as rec_err:
                logger.warning(f"Recommendations preview failed: {rec_err}")
                response["recommendations_preview"] = []

        return response

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"get_paper error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/{arxiv_id}", response_model=dict)
async def delete_paper(arxiv_id: str):
    try:
        db = get_database()
        result = await db.papers.delete_one({"arxiv_id": arxiv_id})
        await db.paper_chunks.delete_many({"arxiv_id": arxiv_id})
        if result.deleted_count == 0:
            raise HTTPException(status_code=404, detail="Paper not found")
        return {"success": True, "message": f"Paper {arxiv_id} deleted"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"delete_paper error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
