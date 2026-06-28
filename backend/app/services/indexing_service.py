import os
import re
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Optional

import numpy as np
from loguru import logger

from app.config import settings


@dataclass
class IndexResult:
    arxiv_id: str
    status: str
    chunk_count: int
    source: str
    message: str = ""


class IndexingService:

    def _fetch_html_text(self, arxiv_id: str) -> Optional[str]:
        try:
            html_url = f"https://arxiv.org/html/{arxiv_id}"
            req = urllib.request.Request(
                html_url,
                headers={"User-Agent": "Mozilla/5.0 ResearchPaperAI/4.0"},
            )
            with urllib.request.urlopen(req, timeout=20) as response:
                html = response.read().decode("utf-8", errors="ignore")
            text = re.sub(r"<[^>]+>", " ", html)
            text = re.sub(r"\s+", " ", text).strip()
            if len(text.split()) > 150:
                return text
            return None
        except Exception as e:
            logger.warning(f"HTML fetch failed for {arxiv_id}: {e}")
            return None

    async def download_pdf(self, arxiv_id: str, pdf_url: str) -> Optional[str]:
        if not pdf_url:
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        os.makedirs(settings.pdf_upload_dir, exist_ok=True)
        dest = os.path.join(settings.pdf_upload_dir, f"{arxiv_id}.pdf")
        if os.path.isfile(dest):
            return dest

        import asyncio
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, lambda: self._download_pdf_sync(arxiv_id, pdf_url, dest)
        )

    def _download_pdf_sync(self, arxiv_id: str, pdf_url: str, dest: str) -> Optional[str]:
        try:
            req = urllib.request.Request(
                pdf_url,
                headers={"User-Agent": "Mozilla/5.0 ResearchPaperAI/4.0"},
            )
            with urllib.request.urlopen(req, timeout=60) as response:
                data = response.read()
            max_bytes = settings.pdf_max_size_mb * 1024 * 1024
            if len(data) > max_bytes:
                logger.warning(f"PDF too large for {arxiv_id}: {len(data)} bytes")
                return None
            with open(dest, "wb") as f:
                f.write(data)
            logger.info(f"Downloaded PDF for {arxiv_id} -> {dest}")
            return dest
        except Exception as e:
            logger.warning(f"PDF download failed for {arxiv_id}: {e}")
            return None

    async def _get_paper_text(self, paper: dict) -> tuple[str, str]:
        """Return (full_text, source) where source is html|pdf|abstract."""
        arxiv_id = paper["arxiv_id"]
        abstract = paper.get("abstract", "")

        html_text = self._fetch_html_text(arxiv_id)
        if html_text:
            return html_text, "html"

        pdf_path = await self.download_pdf(arxiv_id, paper.get("pdf_url", ""))
        if pdf_path:
            from app.services.pdf_service import pdf_service
            result = await pdf_service.parse(pdf_path)
            if not result.is_scanned and result.full_text:
                return result.full_text, "pdf"

        return abstract, "abstract"

    async def index_paper(self, arxiv_id: str, force: bool = False) -> IndexResult:
        from app.database import get_database
        from app.services.arxiv_service import arxiv_service
        from app.services.embedding_service import embedding_service
        from app.services.pdf_service import pdf_service

        db = get_database()
        paper = await db.papers.find_one({"arxiv_id": arxiv_id})

        if not paper:
            paper_data = await arxiv_service.get_paper_by_id(arxiv_id)
            if not paper_data:
                return IndexResult(
                    arxiv_id, "failed", 0, "none", "Paper not found on arXiv"
                )
            paper = paper_data.model_dump()
            await db.papers.insert_one(paper)

        if not force and await self.is_indexed(arxiv_id):
            count = await db.paper_chunks.count_documents({"arxiv_id": arxiv_id})
            return IndexResult(arxiv_id, "indexed", count, "cached")

        await db.papers.update_one(
            {"arxiv_id": arxiv_id},
            {"$set": {"index_status": "pending"}},
        )

        full_text, source = await self._get_paper_text(paper)

        if source == "abstract":
            chunks = pdf_service._build_chunks(full_text)
            index_status = "abstract_only"
        else:
            chunks = pdf_service._build_chunks(full_text)
            index_status = "indexed"

        if not chunks:
            await db.papers.update_one(
                {"arxiv_id": arxiv_id},
                {"$set": {"index_status": "failed", "indexed_at": datetime.now(timezone.utc)}},
            )
            return IndexResult(arxiv_id, "failed", 0, source, "No text to index")

        chunk_texts = [c.text for c in chunks]
        embeddings = await embedding_service._encode_async(
            chunk_texts, batch_size=settings.chunk_index_batch_size
        )

        await db.paper_chunks.delete_many({"arxiv_id": arxiv_id})
        now = datetime.now(timezone.utc)
        docs = []
        for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            docs.append({
                "arxiv_id": arxiv_id,
                "chunk_index": i,
                "text": chunk.text,
                "word_count": chunk.word_count,
                "embedding": emb.tolist(),
                "indexed_at": now,
            })
        if docs:
            await db.paper_chunks.insert_many(docs)

        await db.papers.update_one(
            {"arxiv_id": arxiv_id},
            {"$set": {
                "index_status": index_status,
                "indexed_at": now,
                "chunk_count": len(docs),
            }},
        )

        logger.info(f"Indexed {arxiv_id}: {len(docs)} chunks from {source}")
        return IndexResult(arxiv_id, index_status, len(docs), source)

    async def is_indexed(self, arxiv_id: str) -> bool:
        from app.database import get_database
        db = get_database()
        count = await db.paper_chunks.count_documents({"arxiv_id": arxiv_id})
        return count > 0

    async def retrieve_chunks(
        self, arxiv_id: str, query: str, top_k: int = None
    ) -> List[dict]:
        from app.database import get_database
        from app.services.embedding_service import embedding_service

        top_k = top_k or settings.rag_top_k_chunks
        db = get_database()
        cursor = db.paper_chunks.find({"arxiv_id": arxiv_id}).sort("chunk_index", 1)
        chunks = await cursor.to_list(length=None)
        if not chunks:
            return []

        query_emb = np.array(
            await embedding_service.embed_query(query), dtype=np.float32
        )
        query_emb = query_emb / (np.linalg.norm(query_emb) or 1.0)

        scored = []
        for c in chunks:
            emb = np.array(c["embedding"], dtype=np.float32)
            emb = emb / (np.linalg.norm(emb) or 1.0)
            score = float(np.dot(query_emb, emb))
            scored.append({
                "chunk_index": c["chunk_index"],
                "text": c["text"],
                "score": round(score, 4),
            })

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    async def get_index_status(self, arxiv_id: str) -> dict:
        from app.database import get_database
        db = get_database()
        paper = await db.papers.find_one({"arxiv_id": arxiv_id})
        chunk_count = await db.paper_chunks.count_documents({"arxiv_id": arxiv_id})
        return {
            "arxiv_id": arxiv_id,
            "index_status": (paper or {}).get("index_status", "pending"),
            "chunk_count": chunk_count,
            "indexed_at": (paper or {}).get("indexed_at"),
        }


indexing_service = IndexingService()
