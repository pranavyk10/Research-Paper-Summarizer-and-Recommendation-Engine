import re

from loguru import logger

from app.config import settings
from app.llm.context import (
    fit_chunks_to_budget,
    get_shrink_budgets,
    top_k_for_shrink_step,
    truncate_words,
)
from app.llm.errors import AllProvidersFailedError, should_shrink_context
from app.llm.types import ChatResult, LLMTask
from app.services.llm_service import llm_service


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

    def _context_budget(self) -> int:
        return settings.llm_max_context_chars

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
        budget = max_chars or self._context_budget()
        fitted = fit_chunks_to_budget(chunks, budget)
        context = "\n\n---\n\n".join(
            f"[Excerpt {i + 1}]\n{c}" for i, c in enumerate(fitted)
        )
        user = (
            f"Write a {mode_label} summary of approximately {max_words} words.\n"
            f"Structure: key contribution, methodology, results, limitations (if present).\n\n"
            f"PAPER EXCERPTS:\n{context}"
        )
        return system, user

    def _build_shorten_prompt(
        self,
        summary: str,
        max_words: int,
        max_chars: int = None,
    ) -> tuple[str, str]:
        system = (
            "You compress research summaries without losing key facts. "
            "Do not add new information."
        )
        budget = max_chars or self._context_budget()
        trimmed = truncate_words(summary, max(80, budget // 5))
        user = (
            f"Shorten the following summary to approximately {max_words} words:\n\n"
            f"{trimmed}"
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
        budget = max_chars or self._context_budget()
        fitted = fit_chunks_to_budget(chunks, budget // 2)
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

    def _build_text_prompt(
        self,
        text: str,
        max_words: int,
        max_chars: int = None,
    ) -> tuple[str, str]:
        system = (
            "You are an expert research paper summarizer. "
            "Be concise, accurate, and grounded only in the provided text."
        )
        budget = max_chars or self._context_budget()
        user = (
            f"Summarize the following in approximately {max_words} words:\n\n"
            f"{text[:budget]}"
        )
        return system, user

    def _fallback_summary(self, text: str) -> str:
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        return " ".join(sentences[:3]) if sentences else text[:500]

    @staticmethod
    def _degraded_meta(
        provider: str,
        fallback_reason: str | None = None,
        llm_attempts: list | None = None,
    ) -> dict:
        return {
            "degraded": provider == "fallback",
            "fallback_reason": fallback_reason,
            "llm_attempts": llm_attempts or [],
        }

    async def _chat_with_context_retry(
        self,
        build_prompt,
    ) -> ChatResult:
        """Retry with progressively smaller context on token-limit errors."""
        budgets = get_shrink_budgets()
        last_error = None
        for step, budget in enumerate(budgets):
            try:
                system, user = build_prompt(budget, step)
                return await llm_service.chat(
                    system, user, LLMTask.summarization
                )
            except Exception as exc:
                last_error = exc
                if should_shrink_context(exc):
                    logger.warning(
                        f"LLM context too large ({budget} char budget, step {step}), "
                        f"retrying smaller"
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
        provider = "fallback"
        model = None
        fallback_reason = None
        llm_attempts: list = []
        last_error = None

        for step, budget in enumerate(get_shrink_budgets()):
            try:
                system, user = self._build_text_prompt(text, max_words, max_chars=budget)
                result = await llm_service.chat(
                    system, user, LLMTask.summarization
                )
                provider = result.provider
                model = result.model
                llm_attempts = llm_service.serialize_attempts(result.attempts)
                summary = result.text
                source = provider
                meta = self._degraded_meta(provider, None, llm_attempts)
                from app.services.cache_service import cache_service
                score, label = cache_service.compute_faithfulness_score(summary, text)
                return {
                    "summary": summary,
                    "source": source,
                    "provider": provider,
                    "original_length": len(text.split()),
                    "summary_length": len(summary.split()),
                    "model": model,
                    "faithfulness_score": score,
                    "faithfulness_label": label,
                    **meta,
                }
            except Exception as exc:
                last_error = exc
                if should_shrink_context(exc):
                    continue
                break

        logger.warning(f"LLM failed, using fallback: {last_error}")
        summary = self._fallback_summary(text)
        if isinstance(last_error, AllProvidersFailedError):
            fallback_reason = "all_providers_failed"
            llm_attempts = llm_service.serialize_attempts(last_error.attempts)
        elif should_shrink_context(last_error):
            fallback_reason = "context_exhausted"
        else:
            fallback_reason = "llm_error"

        from app.services.cache_service import cache_service
        score, label = cache_service.compute_faithfulness_score(summary, text)
        meta = self._degraded_meta("fallback", fallback_reason, llm_attempts)
        return {
            "summary": summary,
            "source": "fallback",
            "provider": "fallback",
            "original_length": len(text.split()),
            "summary_length": len(summary.split()),
            "model": model,
            "faithfulness_score": score,
            "faithfulness_label": label,
            **meta,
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
        llm_provider = "fallback"
        model = None
        fallback_reason = None
        llm_attempts: list = []
        chunks_used: list[str] = []
        text_source = "abstract"
        context_for_faith = abstract

        try:
            if operation == "shorten":
                if not existing_summary:
                    raise ValueError("existing_summary required for shorten operation")
                result = await self._chat_with_context_retry(
                    lambda budget, step: self._build_shorten_prompt(
                        existing_summary, max_words, max_chars=budget
                    ),
                )
                summary = result.text
                llm_provider = result.provider
                model = result.model
                llm_attempts = llm_service.serialize_attempts(result.attempts)
                context_for_faith = existing_summary
                text_source = "existing_summary"

            elif operation == "lengthen":
                if not existing_summary:
                    raise ValueError("existing_summary required for lengthen operation")
                if not await indexing_service.is_indexed(arxiv_id):
                    await indexing_service.index_paper(arxiv_id)
                base_top_k = min(settings.rag_top_k_chunks * 2, 16)

                async def _lengthen_with_chunks(budget, step):
                    top_k = top_k_for_shrink_step(step, base_top_k)
                    retrieved = await indexing_service.retrieve_chunks(
                        arxiv_id, retrieval_query, top_k=top_k
                    )
                    nonlocal chunks_used
                    chunks_used = [c["text"] for c in retrieved]
                    return self._build_lengthen_prompt(
                        existing_summary, chunks_used, max_words, max_chars=budget
                    )

                budgets = get_shrink_budgets()
                last_error = None
                for step, budget in enumerate(budgets):
                    try:
                        system, user = await _lengthen_with_chunks(budget, step)
                        result = await llm_service.chat(
                            system, user, LLMTask.summarization
                        )
                        summary = result.text
                        llm_provider = result.provider
                        model = result.model
                        llm_attempts = llm_service.serialize_attempts(result.attempts)
                        context_for_faith = "\n".join(chunks_used) or existing_summary
                        text_source = "rag_chunks" if chunks_used else "existing_summary"
                        break
                    except Exception as exc:
                        last_error = exc
                        if should_shrink_context(exc):
                            continue
                        raise
                else:
                    raise last_error

            elif operation in ("generate", "regenerate"):
                if not await indexing_service.is_indexed(arxiv_id):
                    await indexing_service.index_paper(arxiv_id)
                base_top_k = settings.rag_top_k_chunks

                budgets = get_shrink_budgets()
                last_error = None
                for step, budget in enumerate(budgets):
                    top_k = top_k_for_shrink_step(step, base_top_k)
                    retrieved = await indexing_service.retrieve_chunks(
                        arxiv_id, retrieval_query, top_k=top_k
                    )
                    chunks_used = [c["text"] for c in retrieved]
                    if not chunks_used:
                        system, user = self._build_text_prompt(
                            abstract, max_words, max_chars=budget
                        )
                        text_source = "abstract"
                        context_for_faith = abstract
                    else:
                        system, user = self._build_rag_prompt(
                            chunks_used, max_words, mode, max_chars=budget
                        )
                        text_source = "rag_chunks"
                        context_for_faith = "\n".join(chunks_used)
                    try:
                        result = await llm_service.chat(
                            system, user, LLMTask.summarization
                        )
                        summary = result.text
                        llm_provider = result.provider
                        model = result.model
                        llm_attempts = llm_service.serialize_attempts(result.attempts)
                        break
                    except Exception as exc:
                        last_error = exc
                        if should_shrink_context(exc):
                            continue
                        raise
                else:
                    raise last_error
            else:
                raise ValueError(f"Unknown operation: {operation}")

        except Exception as e:
            logger.warning(f"LLM failed for {arxiv_id}, using fallback: {e}")
            summary = self._fallback_summary(abstract)
            llm_provider = "fallback"
            text_source = "abstract"
            context_for_faith = abstract
            if isinstance(e, AllProvidersFailedError):
                fallback_reason = "all_providers_failed"
                llm_attempts = llm_service.serialize_attempts(e.attempts)
            elif should_shrink_context(e):
                fallback_reason = "context_exhausted"
            else:
                fallback_reason = "llm_error"

        score, label = cache_service.compute_faithfulness_score(
            summary, context_for_faith
        )
        meta = self._degraded_meta(llm_provider, fallback_reason, llm_attempts)

        return {
            "summary": summary,
            "source": f"{llm_provider}_{text_source}",
            "provider": llm_provider,
            "arxiv_id": arxiv_id,
            "original_length": sum(len(c.split()) for c in chunks_used) or len(abstract.split()),
            "summary_length": len(summary.split()),
            "model": model,
            "mode": mode,
            "operation": operation,
            "faithfulness_score": score,
            "faithfulness_label": label,
            "chunks_used": len(chunks_used),
            **meta,
        }

    async def batch_summarize(self, texts: list) -> list:
        summaries = []
        for text in texts:
            summaries.append(await self.summarize(text))
        return summaries


summarization_service = SummarizationService()
