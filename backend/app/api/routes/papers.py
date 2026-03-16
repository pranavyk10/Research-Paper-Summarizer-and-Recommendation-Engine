from fastapi import APIRouter, HTTPException, Query
from typing import Optional
from app.models.schemas import PaperCreate, SearchQuery
from app.services.arxiv_service import arxiv_service
from app.services.embedding_service import embedding_service
from app.services.recommendation_service import recommendation_service
from app.database import get_database
from app.utils.helpers import clean_mongo_doc
from loguru import logger

router = APIRouter(prefix="/papers", tags=["Papers"])


# ── GET /papers/ must be BEFORE GET /papers/{arxiv_id} ──────────────────────
@router.get("/", response_model=dict)
async def list_papers(
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    category: Optional[str] = None,
):
    """List all papers stored in the database."""
    try:
        db = get_database()
        query = {}
        if category:
            query["categories"] = category

        papers = (
            await db.papers.find(query)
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
            "papers": papers,
        }
    except Exception as e:
        logger.error(f"list_papers error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/search", response_model=dict)
async def search_papers(query: SearchQuery):
    """
    Search arXiv, store results in MongoDB,
    generate embeddings and add to FAISS index.
    """
    try:
        papers = await arxiv_service.search_papers(
            query.query,
            max_results=query.max_results,
            category=query.category,
        )

        db = get_database()
        stored_count = 0
        new_papers_for_index = []

        for paper in papers:
            paper_dict = paper.model_dump()

            # Generate embedding for each paper
            try:
                embedding = await embedding_service.embed_paper(
                    paper.title, paper.abstract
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

        # Add newly stored papers to FAISS index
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


@router.get("/{arxiv_id}", response_model=dict)
async def get_paper(arxiv_id: str):
    """Get a single paper by arXiv ID. Fetches from arXiv if not in DB."""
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

        return {"success": True, "paper": clean_mongo_doc(paper)}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"get_paper error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/{arxiv_id}", response_model=dict)
async def delete_paper(arxiv_id: str):
    """Delete a paper from the database."""
    try:
        db = get_database()
        result = await db.papers.delete_one({"arxiv_id": arxiv_id})
        if result.deleted_count == 0:
            raise HTTPException(status_code=404, detail="Paper not found")
        return {"success": True, "message": f"Paper {arxiv_id} deleted"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"delete_paper error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
