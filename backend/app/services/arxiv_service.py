# backend/app/services/arxiv_service.py
# ─────────────────────────────────────────────────────────────────────────────
# Phase 2 Change 9: Two-tier cache integration.
#
# Latency:
#   Cache HIT  → 0–5ms     (was 60–90s — ~10,000× faster for repeated queries)
#   Cache MISS → 60–90s    (same as before — live arXiv network call)
#
# use_cache=False bypasses lookup but still WRITES on miss.
# This means a "Refresh" button in the frontend gives fresh results AND
# benefits the next user who searches the same query.
# ─────────────────────────────────────────────────────────────────────────────

import asyncio
import re
from typing import List, Optional

from loguru import logger

from app.config import settings
from app.models.schemas import PaperCreate


def _strip_version(arxiv_id: str) -> str:
    """Remove version suffix: '2301.12345v3' → '2301.12345'"""
    return re.sub(r"v\d+$", "", arxiv_id.strip())


def _build_cache_key(query: str, category: Optional[str], max_results: int) -> str:
    """
    Deterministic, lowercase cache key.
    'Transformers' and 'transformers' produce the same key.
    Format: "{query}|{category}|{max_results}"
    Example: "large language models|cs.cl|20"
    """
    return (
        f"{query.lower().strip()}"
        f"|{category.lower() if category else ''}"
        f"|{max_results}"
    )


def _dicts_to_paper_creates(raw_papers: List[dict]) -> List[PaperCreate]:
    """
    Deserialize cached paper dicts → PaperCreate Pydantic objects.
    Callers always receive the same type whether from cache or live fetch.
    """
    result = []
    for p in raw_papers:
        try:
            if hasattr(PaperCreate, "model_validate"):   # Pydantic v2
                result.append(PaperCreate.model_validate(p))
            else:                                         # Pydantic v1
                result.append(PaperCreate(**p))
        except Exception as e:
            logger.warning(f"Failed to deserialize cached paper: {e}")
    return result


class ArxivService:

    def __init__(self):
        self.max_results = settings.arxiv_max_results

    # ── Sync helpers (run inside executor) ───────────────────────────────────

    def _search_sync(
        self,
        query: str,
        max_results: int,
        category: Optional[str],
    ) -> List[PaperCreate]:
        """Synchronous arXiv search using the v2.x Client API."""
        import arxiv

        search_query = f"{query} AND cat:{category}" if category else query
        logger.info(f"[arXiv LIVE] '{search_query}' (max={max_results})")

        client = arxiv.Client()
        search = arxiv.Search(
            query=search_query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.SubmittedDate,
            sort_order=arxiv.SortOrder.Descending,
        )

        papers = []
        for result in client.results(search):
            raw_id = result.entry_id.split("/")[-1]
            papers.append(PaperCreate(
                arxiv_id=_strip_version(raw_id),
                title=result.title.strip(),
                authors=[a.name for a in result.authors],
                abstract=result.summary.replace("\n", " ").strip(),
                published=result.published.isoformat(),
                categories=result.categories,
                pdf_url=result.pdf_url or "",
            ))

        logger.info(f"[arXiv LIVE] Fetched {len(papers)} papers")
        return papers

    def _get_by_id_sync(self, arxiv_id: str) -> Optional[PaperCreate]:
        """Synchronous single-paper fetch by arXiv ID."""
        import arxiv

        client = arxiv.Client()
        search = arxiv.Search(id_list=[arxiv_id])
        try:
            result = next(client.results(search))
            return PaperCreate(
                arxiv_id=_strip_version(arxiv_id),
                title=result.title.strip(),
                authors=[a.name for a in result.authors],
                abstract=result.summary.replace("\n", " ").strip(),
                published=result.published.isoformat(),
                categories=result.categories,
                pdf_url=result.pdf_url or "",
            )
        except StopIteration:
            logger.warning(f"Paper not found on arXiv: {arxiv_id}")
            return None

    # ── Public async API ──────────────────────────────────────────────────────

    async def search_papers(
        self,
        query: str,
        max_results: Optional[int] = None,
        category: Optional[str] = None,
        use_cache: bool = True,
    ) -> List[PaperCreate]:
        """
        Search arXiv with two-tier cache (memory → MongoDB → live API).

        Args:
            query:       Search terms.
            max_results: Paper count. Defaults to settings.arxiv_max_results.
            category:    arXiv category filter e.g. "cs.LG". None = all.
            use_cache:   False = bypass cache lookup (still writes on miss).
                         Maps to SearchQuery.use_cache from the request schema.
        """
        from app.services.cache_service import cache_service

        max_results = max_results or self.max_results
        cache_key = _build_cache_key(query, category, max_results)

        # ── Cache lookup ──────────────────────────────────────────────────────
        if use_cache:
            cached = await cache_service.get(cache_key)
            if cached is not None:
                return _dicts_to_paper_creates(cached)
        else:
            logger.info(f"Cache bypassed (use_cache=False): '{cache_key}'")

        # ── Cache MISS: live arXiv fetch ──────────────────────────────────────
        loop = asyncio.get_event_loop()
        papers = await loop.run_in_executor(
            None,
            lambda: self._search_sync(query, max_results, category),
        )

        # ── Write to cache (even on force-refresh) ────────────────────────────
        if papers:
            await cache_service.set(cache_key, papers)
        else:
            logger.warning(
                f"arXiv returned 0 results for '{query}' — skipping cache write"
            )

        return papers

    async def get_paper_by_id(self, arxiv_id: str) -> Optional[PaperCreate]:
        """Single-paper fetch by ID. Not cached — IDs are unique per call."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            lambda: self._get_by_id_sync(arxiv_id),
        )


arxiv_service = ArxivService()