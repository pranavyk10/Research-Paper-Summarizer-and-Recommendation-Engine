from fastapi import APIRouter
from app.api.routes.papers import router as papers_router
from app.api.routes.summarize import router as summarize_router
from app.api.routes.recommend import router as recommend_router
from app.api.routes.rag import router as rag_router

api_router = APIRouter()

api_router.include_router(papers_router)
api_router.include_router(summarize_router)
api_router.include_router(recommend_router)
api_router.include_router(rag_router)
