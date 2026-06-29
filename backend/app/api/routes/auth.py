from fastapi import APIRouter, Depends

from app.models.schemas import UserCreate, UserLogin, TokenResponse, UserProfile, ChangePasswordRequest
from app.services.auth_service import auth_service
from app.utils.deps import get_current_user

router = APIRouter(prefix="/auth", tags=["Auth"])


@router.post("/register", response_model=dict)
async def register(request: UserCreate):
    result = await auth_service.register(request.email, request.password)
    return {"success": True, **result}


@router.post("/login", response_model=TokenResponse)
async def login(request: UserLogin):
    result = await auth_service.login(request.email, request.password)
    return TokenResponse(
        access_token=result["access_token"],
        token_type=result["token_type"],
    )


@router.get("/me", response_model=UserProfile)
async def get_me(user: dict = Depends(get_current_user)):
    return UserProfile(
        id=user["id"],
        email=user["email"],
        created_at=user.get("created_at"),
        summary_count=user.get("summary_count", 0),
        papers_saved_count=user.get("papers_saved_count", 0),
    )


@router.post("/change-password")
async def change_password(
    request: ChangePasswordRequest,
    user: dict = Depends(get_current_user),
):
    return await auth_service.change_password(
        user["id"], request.current_password, request.new_password
    )
