from fastapi import APIRouter, Depends

from app.models.schemas import (
    CollectionCreate,
    CollectionResponse,
    CollectionDetailResponse,
    ExportResponse,
)
from app.services.collection_service import collection_service
from app.utils.deps import get_current_user

router = APIRouter(prefix="/collections", tags=["Collections"])


@router.get("/", response_model=dict)
async def list_collections(user: dict = Depends(get_current_user)):
    cols = await collection_service.list_collections(user["id"])
    return {"success": True, "collections": cols}


@router.post("/", response_model=CollectionResponse)
async def create_collection(
    request: CollectionCreate,
    user: dict = Depends(get_current_user),
):
    col = await collection_service.create_collection(user["id"], request.name)
    return CollectionResponse(**col)


@router.get("/{name}", response_model=CollectionDetailResponse)
async def get_collection(name: str, user: dict = Depends(get_current_user)):
    col = await collection_service.get_collection(user["id"], name)
    return CollectionDetailResponse(**col)


@router.post("/{name}/papers/{arxiv_id}", response_model=dict)
async def add_paper_to_collection(
    name: str,
    arxiv_id: str,
    user: dict = Depends(get_current_user),
):
    result = await collection_service.add_paper(user["id"], name, arxiv_id)
    return result


@router.delete("/{name}/papers/{arxiv_id}", response_model=dict)
async def remove_paper_from_collection(
    name: str,
    arxiv_id: str,
    user: dict = Depends(get_current_user),
):
    result = await collection_service.remove_paper(user["id"], name, arxiv_id)
    return result


@router.delete("/{name}", response_model=dict)
async def delete_collection(name: str, user: dict = Depends(get_current_user)):
    return await collection_service.delete_collection(user["id"], name)


@router.get("/{name}/export", response_model=ExportResponse)
async def export_collection(name: str, user: dict = Depends(get_current_user)):
    content = await collection_service.export_markdown(user["id"], name)
    return ExportResponse(name=name, format="markdown", content=content)
