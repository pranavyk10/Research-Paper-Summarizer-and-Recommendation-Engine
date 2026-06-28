import asyncio
from typing import Optional

from loguru import logger

from app.config import settings
from app.services.llm_service import llm_service


class RAGService:

    @property
    def model(self):
        return llm_service.get_client() if llm_service.configured else None

    @property
    def device(self):
        return "groq_api"

    def _build_followup_prompt(
        self,
        question: str,
        title: str,
        chunks: list[dict],
        summary: str = "",
    ) -> tuple[str, str]:
        chunk_text = "\n\n---\n\n".join(
            f"[Excerpt {i + 1}]\n{c['text']}" for i, c in enumerate(chunks)
        )
        system = (
            "You are a research assistant. Answer using ONLY the provided "
            "paper excerpts. If the answer is not in the excerpts, say "
            "'This paper does not address that topic.'"
        )
        user = (
            f"Title: {title}\n\n"
            f"Summary: {summary}\n\n"
            f"EXCERPTS:\n{chunk_text}\n\n"
            f"QUESTION: {question}\n\n"
            f"ANSWER:"
        )
        return system, user

    def _build_multi_paper_prompt(
        self,
        question: str,
        contexts: list[dict],
    ) -> tuple[str, str]:
        parts = []
        for ctx in contexts:
            chunk_bits = "\n".join(
                f"  - {c['text'][:400]}" for c in ctx.get("chunks", [])
            )
            parts.append(
                f"Paper [{ctx['arxiv_id']}]: {ctx['title']}\n{chunk_bits}"
            )
        system = (
            "You are a research assistant. Answer the question using ONLY "
            "the provided paper excerpts. Cite papers by arXiv ID in brackets."
        )
        user = f"CONTEXT:\n\n" + "\n\n".join(parts) + f"\n\nQUESTION: {question}\n\nANSWER:"
        return system, user

    async def answer_followup(
        self,
        arxiv_id: str,
        question: str,
        summary_context: str = None,
    ) -> dict:
        from app.database import get_database
        from app.services.indexing_service import indexing_service

        db = get_database()
        paper = await db.papers.find_one({"arxiv_id": arxiv_id})

        if not paper:
            return {
                "arxiv_id": arxiv_id,
                "question": question,
                "answer": "Paper not found in database.",
                "model_used": settings.groq_rag_model,
            }

        title = paper.get("title", "Unknown Paper")
        summary = summary_context or paper.get("summary", "") or paper.get("abstract", "")

        if not await indexing_service.is_indexed(arxiv_id):
            await indexing_service.index_paper(arxiv_id)

        chunks = await indexing_service.retrieve_chunks(
            arxiv_id, question, top_k=settings.rag_top_k
        )
        if not chunks:
            chunks = [{"text": paper.get("abstract", ""), "score": 0.0}]

        system, user = self._build_followup_prompt(question, title, chunks, summary)

        try:
            answer = await llm_service.chat(
                system, user, settings.groq_rag_model,
                max_tokens=settings.rag_max_new_tokens,
                temperature=0.2,
            )
        except Exception as e:
            logger.warning(f"Groq RAG failed for {arxiv_id}: {e}")
            answer = "Unable to generate an answer at this time."

        return {
            "arxiv_id": arxiv_id,
            "question": question,
            "answer": answer,
            "model_used": settings.groq_rag_model,
            "title": title,
        }

    async def answer(
        self,
        question: str,
        top_k: int = 5,
        filters: Optional[dict] = None,
    ) -> dict:
        from app.services.embedding_service import embedding_service
        from app.services.recommendation_service import recommendation_service
        from app.services.indexing_service import indexing_service
        from app.database import get_database

        embedding = await embedding_service.embed_query(question)
        candidates = await recommendation_service.search_similar(embedding, k=top_k * 2)

        if filters:
            candidates = recommendation_service._apply_filters(candidates, filters)

        candidates = candidates[:top_k]
        db = get_database()
        contexts = []
        sources = []

        for rank, cand in enumerate(candidates, start=1):
            arxiv_id = cand["paper_id"]
            paper = await db.papers.find_one({"arxiv_id": arxiv_id})
            if not paper:
                continue

            if not await indexing_service.is_indexed(arxiv_id):
                await indexing_service.index_paper(arxiv_id)

            chunks = await indexing_service.retrieve_chunks(arxiv_id, question, top_k=2)
            contexts.append({
                "arxiv_id": arxiv_id,
                "title": paper.get("title", ""),
                "chunks": chunks,
            })
            sources.append({
                "arxiv_id": arxiv_id,
                "title": paper.get("title", ""),
                "abstract": paper.get("abstract", "")[:300],
                "score": cand.get("score", 0.0),
                "rank": rank,
            })

        if not contexts:
            return {
                "question": question,
                "answer": "No indexed papers found. Search for papers first.",
                "sources": [],
                "model_used": settings.groq_rag_model,
            }

        system, user = self._build_multi_paper_prompt(question, contexts)

        try:
            answer = await llm_service.chat(
                system, user, settings.groq_rag_model,
                max_tokens=settings.rag_max_new_tokens,
                temperature=0.2,
            )
        except Exception as e:
            logger.error(f"Multi-paper RAG failed: {e}")
            answer = "Unable to generate an answer at this time."

        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "model_used": settings.groq_rag_model,
        }

    def get_model(self):
        return self.model


rag_service = RAGService()
