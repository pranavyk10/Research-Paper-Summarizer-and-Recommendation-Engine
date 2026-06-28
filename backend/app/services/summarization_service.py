import asyncio
import re
from typing import List, Optional

from loguru import logger

from app.config import settings
from app.services.llm_service import llm_service


def _is_context_too_large(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        token in msg
        for token in ("413", "too large", "tokens per minute", "request too large", "rate_limit")
    )


class SummarizationService:

    def __init__(self):
        pass

    @property
    def pipeline(self):
        return llm_service.get_client() if llm_service.configured else None

    MODE_RETRIEVAL_QUERIES = {
        "overview": "main contributions problem methodology results",
        "methodology": "method approach architecture algorithm training",
        "results": "results experiments metrics evaluation performance",
        "limitations": "limitations future work weaknesses",
    }

    def _truncate_words(self, text: str, max_words: int) -> str:
        words = text.split()
        if len(words) <= max_words:
            return text
        return " ".join(words[:max_words])

    def _fit_chunks_to_budget(self, chunks: List[str], max_chars: int) -> List[str]:
        """Trim chunks so the Groq prompt stays under token limits."""
        if not chunks:
            return chunks

        per_chunk_words = max(120, min(350, max_chars // max(len(chunks), 1) // 5))
        trimmed = [self._truncate_words(c, per_chunk_words) for c in chunks]

        joined = "\n\n".join(trimmed)
        if len(joined) <= max_chars:
            return trimmed

        # Still too large — keep fewer chunks.
        keep = max(2, len(trimmed) * max_chars // max(len(joined), 1))
        return trimmed[:keep]

    def _build_rag_prompt(
        self,
        chunks: list[str],
        max_words: int,
        mode: str,
        max_chars: int = None,
    ) -> tuple[str, str]:
        system = (
            "You are an expert research paper summarizer. "
            "Use ONLY the provided excerpts from the paper. "
            "Do not add information not present in the excerpts. "
            "If something is not covered, omit it rather than guessing."
        )
        mode_label = mode.replace("_", " ").title()
        budget = max_chars or settings.groq_max_context_chars
        fitted = self._fit_chunks_to_budget(chunks, budget)
        context = "\n\n---\n\n".join(
            f"[Excerpt {i + 1}]\n{c}" for i, c in enumerate(fitted)
        )
        user = (
            f"Write a {mode_label} summary of approximately {max_words} words.\n"
            f"Structure: key contribution, methodology, results, limitations (if present).\n\n"
            f"PAPER EXCERPTS:\n{context}"
        )
        return system, user

    def _build_shorten_prompt(self, summary: str, max_words: int) -> tuple[str, str]:
        system = (
            "You compress research summaries without losing key facts. "
            "Do not add new information."
        )
        user = (
            f"Shorten the following summary to approximately {max_words} words:\n\n"
            f"{summary}"
        )
        return system, user

    def _build_lengthen_prompt(
        self,
        summary: str,
        chunks: list[str],
        max_words: int,
        max_chars: int = None,
    ) -> tuple[str, str]:
        system = (
            "You expand research summaries using only the provided excerpts. "
            "Do not invent facts."
        )
        budget = max_chars or settings.groq_max_context_chars
        fitted = self._fit_chunks_to_budget(chunks, budget // 2)
        context = "\n\n---\n\n".join(
            f"[Excerpt {i + 1}]\n{c}" for i, c in enumerate(fitted)
        )
        user = (
            f"Expand the following summary to approximately {max_words} words "
            f"using additional detail from the excerpts:\n\n"
            f"CURRENT SUMMARY:\n{summary}\n\n"
            f"ADDITIONAL EXCERPTS:\n{context}"
        )
        return system, user

    def _build_text_prompt(self, text: str, max_words: int) -> tuple[str, str]:
        system = (
            "You are an expert research paper summarizer. "
            "Be concise, accurate, and grounded only in the provided text."
        )
        user = (
            f"Summarize the following in approximately {max_words} words:\n\n"
            f"{text[:12000]}"
        )
        return system, user

    def _fallback_summary(self, text: str) -> str:
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        return " ".join(sentences[:3]) if sentences else text[:500]

    async def _chat_with_context_retry(
        self,
        build_prompt,
        model: str,
    ) -> str:
        """Retry Groq calls with progressively smaller context on token-limit errors."""
        budgets = [
            settings.groq_max_context_chars,
            int(settings.groq_max_context_chars * 0.65),
            int(settings.groq_max_context_chars * 0.4),
        ]
        last_error = None
        for budget in budgets:
            try:
                system, user = build_prompt(budget)
                return await llm_service.chat(system, user, model)
            except Exception as exc:
                last_error = exc
                if _is_context_too_large(exc):
                    logger.warning(
                        f"Groq context too large ({budget} char budget), retrying smaller"
                    )
                    continue
                raise
        raise last_error

    async def summarize(
        self,
        text: str,
        max_length: int = None,
        min_length: int = None,
    ) -> dict:
        max_words = max_length or settings.max_summary_words
        system, user = self._build_text_prompt(text, max_words)
        try:
            summary = await llm_service.chat(
                system, user, settings.groq_summarization_model
            )
            source = "groq"
        except Exception as e:
            logger.warning(f"Groq failed, using fallback: {e}")
            summary = self._fallback_summary(text)
            source = "fallback"

        from app.services.cache_service import cache_service
        score, label = cache_service.compute_faithfulness_score(summary, text)

        return {
            "summary": summary,
            "source": source,
            "original_length": len(text.split()),
            "summary_length": len(summary.split()),
            "model": settings.groq_summarization_model,
            "faithfulness_score": score,
            "faithfulness_label": label,
        }

    async def summarize_full_paper(
        self,
        arxiv_id: str,
        pdf_url: str,
        abstract: str,
        max_words: int = 200,
        mode: str = "overview",
        operation: str = "generate",
        existing_summary: str = None,
        force_refresh: bool = False,
    ) -> dict:
        from app.services.indexing_service import indexing_service
        from app.services.cache_service import cache_service

        retrieval_query = self.MODE_RETRIEVAL_QUERIES.get(mode, mode)
        chunks_used = []

        if operation in ("generate", "regenerate", "lengthen"):
            if not await indexing_service.is_indexed(arxiv_id):
                await indexing_service.index_paper(arxiv_id)
            top_k = settings.rag_top_k_chunks
            if operation == "lengthen":
                top_k = min(top_k * 2, 16)
            retrieved = await indexing_service.retrieve_chunks(
                arxiv_id, retrieval_query, top_k=top_k
            )
            chunks_used = [c["text"] for c in retrieved]

        try:
            groq_source = "groq"
            if operation == "shorten":
                if not existing_summary:
                    raise ValueError("existing_summary required for shorten operation")
                system, user = self._build_shorten_prompt(existing_summary, max_words)
                context_for_faith = existing_summary
                text_source = "existing_summary"
                summary = await llm_service.chat(
                    system, user, settings.groq_summarization_model
                )
            elif operation == "lengthen":
                if not existing_summary:
                    raise ValueError("existing_summary required for lengthen operation")
                context_for_faith = "\n".join(chunks_used)
                text_source = "rag_chunks" if chunks_used else "existing_summary"
                summary = await self._chat_with_context_retry(
                    lambda budget: self._build_lengthen_prompt(
                        existing_summary, chunks_used, max_words, max_chars=budget
                    ),
                    settings.groq_summarization_model,
                )
            elif not chunks_used:
                full_text = abstract
                text_source = "abstract"
                context_for_faith = full_text
                system, user = self._build_text_prompt(full_text, max_words)
                summary = await llm_service.chat(
                    system, user, settings.groq_summarization_model
                )
            else:
                text_source = "rag_chunks"
                context_for_faith = "\n".join(chunks_used)
                summary = await self._chat_with_context_retry(
                    lambda budget: self._build_rag_prompt(
                        chunks_used, max_words, mode, max_chars=budget
                    ),
                    settings.groq_summarization_model,
                )

        except Exception as e:
            logger.warning(f"Groq failed for {arxiv_id}, using fallback: {e}")
            summary = self._fallback_summary(abstract)
            groq_source = "fallback"
            text_source = "abstract"
            context_for_faith = abstract

        score, label = cache_service.compute_faithfulness_score(
            summary, context_for_faith
        )

        return {
            "summary": summary,
            "source": f"{groq_source}_{text_source}",
            "arxiv_id": arxiv_id,
            "original_length": sum(len(c.split()) for c in chunks_used) or len(abstract.split()),
            "summary_length": len(summary.split()),
            "model": settings.groq_summarization_model,
            "mode": mode,
            "operation": operation,
            "faithfulness_score": score,
            "faithfulness_label": label,
            "chunks_used": len(chunks_used),
        }

    async def batch_summarize(self, texts: list) -> list:
        summaries = []
        for text in texts:
            summaries.append(await self.summarize(text))
        return summaries


summarization_service = SummarizationService()
