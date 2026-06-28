from datetime import datetime, timezone

from bson import ObjectId
from fastapi import HTTPException
from loguru import logger

from app.database import get_database


class CollectionService:

    async def list_collections(self, user_id: str) -> list:
        db = get_database()
        cursor = db.collections.find({"user_id": user_id}).sort("name", 1)
        cols = await cursor.to_list(length=None)
        return [{
            "name": c["name"],
            "paper_count": len(c.get("paper_ids", [])),
            "created_at": c.get("created_at"),
            "updated_at": c.get("updated_at"),
        } for c in cols]

    async def create_collection(self, user_id: str, name: str) -> dict:
        db = get_database()
        name = name.strip()
        existing = await db.collections.find_one({"user_id": user_id, "name": name})
        if existing:
            raise HTTPException(status_code=400, detail="Collection already exists")

        now = datetime.now(timezone.utc)
        doc = {
            "user_id": user_id,
            "name": name,
            "paper_ids": [],
            "created_at": now,
            "updated_at": now,
        }
        await db.collections.insert_one(doc)
        return {"name": name, "paper_count": 0, "created_at": now, "updated_at": now}

    async def get_collection(self, user_id: str, name: str) -> dict:
        db = get_database()
        col = await db.collections.find_one({"user_id": user_id, "name": name})
        if not col:
            raise HTTPException(status_code=404, detail="Collection not found")

        papers = []
        for arxiv_id in col.get("paper_ids", []):
            paper = await db.papers.find_one({"arxiv_id": arxiv_id})
            if paper:
                paper["_id"] = str(paper["_id"])
            papers.append({"arxiv_id": arxiv_id, "paper": paper})

        return {
            "name": name,
            "papers": papers,
            "paper_count": len(col.get("paper_ids", [])),
        }

    async def add_paper(self, user_id: str, name: str, arxiv_id: str) -> dict:
        db = get_database()
        col = await db.collections.find_one({"user_id": user_id, "name": name})
        if not col:
            raise HTTPException(status_code=404, detail="Collection not found")

        paper = await db.papers.find_one({"arxiv_id": arxiv_id})
        if not paper:
            raise HTTPException(
                status_code=404,
                detail=f"Paper '{arxiv_id}' not in database. Search for it first.",
            )

        paper_ids = col.get("paper_ids", [])
        if arxiv_id not in paper_ids:
            paper_ids.append(arxiv_id)
            await db.collections.update_one(
                {"user_id": user_id, "name": name},
                {"$set": {"paper_ids": paper_ids, "updated_at": datetime.now(timezone.utc)}},
            )
            await db.users.update_one(
                {"_id": ObjectId(user_id)},
                {"$inc": {"papers_saved_count": 1}},
            )

        return {"success": True, "name": name, "arxiv_id": arxiv_id, "paper_count": len(paper_ids)}

    async def remove_paper(self, user_id: str, name: str, arxiv_id: str) -> dict:
        db = get_database()
        col = await db.collections.find_one({"user_id": user_id, "name": name})
        if not col:
            raise HTTPException(status_code=404, detail="Collection not found")

        paper_ids = [p for p in col.get("paper_ids", []) if p != arxiv_id]
        await db.collections.update_one(
            {"user_id": user_id, "name": name},
            {"$set": {"paper_ids": paper_ids, "updated_at": datetime.now(timezone.utc)}},
        )
        return {"success": True, "name": name, "arxiv_id": arxiv_id, "paper_count": len(paper_ids)}

    async def delete_collection(self, user_id: str, name: str) -> dict:
        db = get_database()
        result = await db.collections.delete_one({"user_id": user_id, "name": name})
        if result.deleted_count == 0:
            raise HTTPException(status_code=404, detail="Collection not found")
        return {"success": True, "message": f"Collection '{name}' deleted"}

    async def _get_best_summary(self, user_id: str, arxiv_id: str, paper: dict) -> str:
        db = get_database()
        user_sum = await db.user_summaries.find_one(
            {"user_id": user_id, "arxiv_id": arxiv_id},
            sort=[("created_at", -1)],
        )
        if user_sum:
            return user_sum.get("summary", "")

        for key, val in paper.items():
            if key.startswith("summary_full_") and isinstance(val, str):
                return val
        return paper.get("summary", paper.get("abstract", ""))

    async def export_markdown(self, user_id: str, name: str) -> str:
        col_data = await self.get_collection(user_id, name)
        lines = [f"# Collection: {name}", ""]

        for item in col_data["papers"]:
            paper = item.get("paper") or {}
            arxiv_id = item["arxiv_id"]
            title = paper.get("title", arxiv_id)
            authors = ", ".join(paper.get("authors", []))
            summary = await self._get_best_summary(user_id, arxiv_id, paper)

            lines.append(f"## {title} (arxiv:{arxiv_id})")
            lines.append(f"**Authors:** {authors}")
            lines.append(f"**Published:** {paper.get('published', 'N/A')[:10]}")
            lines.append(f"**Categories:** {', '.join(paper.get('categories', []))}")
            lines.append("")
            lines.append("**Summary:**")
            lines.append(summary)
            lines.append("")
            lines.append("---")
            lines.append("")

        logger.info(f"Exported collection '{name}' for user {user_id}")
        return "\n".join(lines)


collection_service = CollectionService()
