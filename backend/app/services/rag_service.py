from typing import Optional

from loguru import logger

from app.config import settings
from app.llm.context import (
    fit_chunk_dicts_to_budget,
    get_shrink_budgets,
    top_k_for_shrink_step,
    truncate_words,
)
from app.llm.errors import AllProvidersFailedError, should_shrink_context
from app.llm.types import LLMTask
from app.services.llm_service import llm_service


class RAGService:

    SUMMARY_CONTEXT_MAX_WORDS = 200

    @property
    def model(self):
        return llm_service.get_client() if llm_service.configured else None

    @property
    def device(self):
        return "llm_api"

    def _context_budget(self) -> int:
        return settings.llm_max_context_chars

    def _truncate_summary(self, summary: str) -> str:
        return truncate_words(summary or "", self.SUMMARY_CONTEXT_MAX_WORDS)

    def _build_followup_prompt(
        self,
        question: str,
        title: str,
        chunks: list[dict],
        summary: str = "",
        max_chars: int = None,
    ) -> tuple[str, str]:
        budget = max_chars or self._context_budget()
        summary = self._truncate_summary(summary)
        fitted = fit_chunk_dicts_to_budget(chunks, budget - len(title) - len(summary) - 200)
        chunk_text = "\n\n---\n\n".join(
            f"[Excerpt {i + 1}]\n{c['text']}" for i, c in enumerate(fitted)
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
        max_chars: int = None,
    ) -> tuple[str, str]:
        budget = max_chars or self._context_budget()
        per_paper = max(800, budget // max(len(contexts), 1))
        parts = []
        for ctx in contexts:
            fitted = fit_chunk_dicts_to_budget(ctx.get("chunks", []), per_paper // 2)
            chunk_bits = "\n".join(
                f"  - {c['text'][:400]}" for c in fitted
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

    @staticmethod
    def _extractive_fallback(chunks: list[dict], top_n: int = 2) -> str:
        parts = []
        for i, c in enumerate(chunks[:top_n]):
            text = c.get("text", "")[:600]
            parts.append(f"[Excerpt {i + 1}]\n{text}")
        return (
            "Based on the most relevant excerpts from this paper:\n\n"
            + "\n\n".join(parts)
            + "\n\n(LLM unavailable — showing retrieved passages only.)"
        )

    @staticmethod
    def _degraded_response(
        model_used: str,
        fallback_reason: str | None = None,
        llm_attempts: list | None = None,
    ) -> dict:
        return {
            "degraded": model_used == "extractive_fallback",
            "fallback_reason": fallback_reason,
            "llm_attempts": llm_attempts or [],
        }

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
                "model_used": "none",
                "provider_used": None,
                "degraded": True,
                "fallback_reason": "paper_not_found",
                "llm_attempts": [],
            }

        title = paper.get("title", "Unknown Paper")
        summary = summary_context or paper.get("summary", "") or paper.get("abstract", "")

        if not await indexing_service.is_indexed(arxiv_id):
            await indexing_service.index_paper(arxiv_id)

        base_top_k = settings.rag_top_k
        model_used = "extractive_fallback"
        provider_used = None
        fallback_reason = None
        llm_attempts: list = []
        chunks = [{"text": paper.get("abstract", ""), "score": 0.0}]
        last_error = None

        for step, budget in enumerate(get_shrink_budgets()):
            top_k = top_k_for_shrink_step(step, base_top_k)
            chunks = await indexing_service.retrieve_chunks(
                arxiv_id, question, top_k=top_k
            )
            if not chunks:
                chunks = [{"text": paper.get("abstract", ""), "score": 0.0}]
            try:
                system, user = self._build_followup_prompt(
                    question, title, chunks, summary, max_chars=budget
                )
                result = await llm_service.chat(
                    system,
                    user,
                    LLMTask.rag,
                    max_tokens=settings.rag_max_new_tokens,
                    temperature=0.2,
                )
                answer = result.text
                model_used = result.model_used
                provider_used = result.provider
                llm_attempts = llm_service.serialize_attempts(result.attempts)
                meta = self._degraded_response(model_used, None, llm_attempts)
                return {
                    "arxiv_id": arxiv_id,
                    "question": question,
                    "answer": answer,
                    "model_used": model_used,
                    "provider_used": provider_used,
                    "title": title,
                    **meta,
                }
            except Exception as exc:
                last_error = exc
                if should_shrink_context(exc):
                    logger.warning(
                        f"RAG context too large ({budget} char budget, step {step}), "
                        f"retrying smaller"
                    )
                    continue
                break

        if isinstance(last_error, AllProvidersFailedError):
            fallback_reason = "all_providers_failed"
            llm_attempts = llm_service.serialize_attempts(last_error.attempts)
        elif should_shrink_context(last_error):
            fallback_reason = "context_exhausted"
        else:
            fallback_reason = "llm_error"

        logger.warning(f"RAG failed for {arxiv_id}: {last_error}")
        answer = self._extractive_fallback(chunks)
        meta = self._degraded_response(model_used, fallback_reason, llm_attempts)
        return {
            "arxiv_id": arxiv_id,
            "question": question,
            "answer": answer,
            "model_used": model_used,
            "provider_used": provider_used,
            "title": title,
            **meta,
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

        async def _load_contexts(per_paper_k: int) -> tuple[list[dict], list[dict], list]:
            contexts = []
            sources = []
            all_chunks: list[dict] = []
            for rank, cand in enumerate(candidates, start=1):
                arxiv_id = cand["paper_id"]
                paper = await db.papers.find_one({"arxiv_id": arxiv_id})
                if not paper:
                    continue

                if not await indexing_service.is_indexed(arxiv_id):
                    await indexing_service.index_paper(arxiv_id)

                chunks = await indexing_service.retrieve_chunks(
                    arxiv_id, question, top_k=per_paper_k
                )
                all_chunks.extend(chunks)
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
            return contexts, sources, all_chunks

        contexts, sources, all_chunks = await _load_contexts(2)

        if not contexts:
            return {
                "question": question,
                "answer": "No indexed papers found. Search for papers first.",
                "sources": [],
                "model_used": "none",
                "provider_used": None,
                "degraded": True,
                "fallback_reason": "no_indexed_papers",
                "llm_attempts": [],
            }

        model_used = "extractive_fallback"
        provider_used = None
        fallback_reason = None
        llm_attempts: list = []
        last_error = None

        for step, budget in enumerate(get_shrink_budgets()):
            per_paper_k = top_k_for_shrink_step(step, 2)
            step_contexts, _, step_chunks = await _load_contexts(per_paper_k)
            try:
                system, user = self._build_multi_paper_prompt(
                    question, step_contexts, max_chars=budget
                )
                result = await llm_service.chat(
                    system,
                    user,
                    LLMTask.rag,
                    max_tokens=settings.rag_max_new_tokens,
                    temperature=0.2,
                )
                answer = result.text
                model_used = result.model_used
                provider_used = result.provider
                llm_attempts = llm_service.serialize_attempts(result.attempts)
                meta = self._degraded_response(model_used, None, llm_attempts)
                return {
                    "question": question,
                    "answer": answer,
                    "sources": sources,
                    "model_used": model_used,
                    "provider_used": provider_used,
                    **meta,
                }
            except Exception as exc:
                last_error = exc
                if should_shrink_context(exc):
                    logger.warning(
                        f"Multi-paper RAG context too large ({budget} chars, step {step}), "
                        f"retrying smaller"
                    )
                    continue
                break

        if isinstance(last_error, AllProvidersFailedError):
            fallback_reason = "all_providers_failed"
            llm_attempts = llm_service.serialize_attempts(last_error.attempts)
        elif should_shrink_context(last_error):
            fallback_reason = "context_exhausted"
        else:
            fallback_reason = "llm_error"
            if isinstance(last_error, AllProvidersFailedError):
                llm_attempts = llm_service.serialize_attempts(last_error.attempts)

        logger.error(f"Multi-paper RAG failed: {last_error}")
        answer = self._extractive_fallback(all_chunks)
        meta = self._degraded_response(model_used, fallback_reason, llm_attempts)
        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "model_used": model_used,
            "provider_used": provider_used,
            **meta,
        }

    def get_model(self):
        return self.model


rag_service = RAGService()
