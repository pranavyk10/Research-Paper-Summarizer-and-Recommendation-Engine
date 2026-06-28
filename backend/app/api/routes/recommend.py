from fastapi import APIRouter, HTTPException
from app.models.schemas import RecommendRequest
from app.services.recommendation_service import recommendation_service
from app.utils.helpers import clean_mongo_doc
from loguru import logger

router = APIRouter(prefix="/recommend", tags=["Recommendations"])


@router.post("/", response_model=dict)
async def get_recommendations(request: RecommendRequest):
    """
    Get paper recommendations.
    Provide either paper_id (similar papers) or query (semantic search).
    Score is cosine similarity: 1.0 = identical, 0.0 = unrelated.
    """
    try:
        if not request.paper_id and not request.query:
            raise HTTPException(
                status_code=400,
                detail="Provide either 'paper_id' or 'query'",
            )

        if request.paper_id:
            results = await recommendation_service.recommend_by_paper(
                request.paper_id, k=request.k
            )
            query_info = {"type": "paper_similarity", "paper_id": request.paper_id}

        else:
            results = await recommendation_service.recommend_by_query(
                request.query, k=request.k, filters=request.filters
            )
            query_info = {"type": "semantic_query", "query": request.query}

        # Clean ObjectIds in nested paper dicts
        for result in results:
            if result.get("paper"):
                result["paper"] = clean_mongo_doc(result["paper"])

        return {
            "success": True,
            "count": len(results),
            "query_info": query_info,
            "recommendations": results,
        }

    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"get_recommendations error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/build-index", response_model=dict)
async def build_index():
    """
    Rebuild the FAISS index from all papers in MongoDB.
    Run this after bulk-importing papers.
    """
    try:
        logger.info("Rebuilding FAISS index...")
        await recommendation_service.rebuild_index()
        return {
            "success": True,
            "message": f"FAISS index built with {len(recommendation_service.paper_ids)} papers",
        }
    except Exception as e:
        logger.error(f"build_index error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/status", response_model=dict)
async def index_status():
    """Check how many papers are currently in the FAISS index."""
    return {
        "success": True,
        "indexed_papers": len(recommendation_service.paper_ids),
        "index_loaded": recommendation_service._index is not None,
    }
