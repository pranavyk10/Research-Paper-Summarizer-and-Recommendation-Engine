from datetime import datetime, timezone

from bson import ObjectId
from fastapi import HTTPException
from loguru import logger

from app.database import get_database
from app.utils.deps import create_access_token, hash_password, verify_password


class AuthService:

    async def register(self, email: str, password: str) -> dict:
        db = get_database()
        email = email.lower().strip()
        existing = await db.users.find_one({"email": email})
        if existing:
            raise HTTPException(status_code=400, detail="Email already registered")

        now = datetime.now(timezone.utc)
        doc = {
            "email": email,
            "hashed_password": hash_password(password),
            "created_at": now,
            "summary_count": 0,
            "papers_saved_count": 0,
        }
        result = await db.users.insert_one(doc)
        user_id = str(result.inserted_id)
        token = create_access_token(user_id, email)
        logger.info(f"Registered user: {email}")
        return {
            "access_token": token,
            "token_type": "bearer",
            "user": {
                "id": user_id,
                "email": email,
                "created_at": now,
                "summary_count": 0,
                "papers_saved_count": 0,
            },
        }

    async def login(self, email: str, password: str) -> dict:
        db = get_database()
        email = email.lower().strip()
        user = await db.users.find_one({"email": email})
        if not user or not verify_password(password, user["hashed_password"]):
            raise HTTPException(status_code=401, detail="Invalid email or password")

        user_id = str(user["_id"])
        token = create_access_token(user_id, email)
        return {
            "access_token": token,
            "token_type": "bearer",
            "user": {
                "id": user_id,
                "email": user["email"],
                "created_at": user.get("created_at"),
                "summary_count": user.get("summary_count", 0),
                "papers_saved_count": user.get("papers_saved_count", 0),
            },
        }

    async def increment_summary_count(self, user_id: str):
        db = get_database()
        await db.users.update_one(
            {"_id": ObjectId(user_id)},
            {"$inc": {"summary_count": 1}},
        )


auth_service = AuthService()
