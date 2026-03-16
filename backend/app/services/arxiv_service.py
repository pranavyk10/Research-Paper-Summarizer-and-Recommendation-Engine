import asyncio
import re
from typing import List, Optional
from loguru import logger
from app.models.schemas import PaperCreate
from app.config import settings


def _strip_version(arxiv_id: str) -> str:
    """Remove version suffix: '2301.12345v3' → '2301.12345'"""
    return re.sub(r'v\d+$', '', arxiv_id.strip())


class ArxivService:
    def __init__(self):
        self.max_results = settings.arxiv_max_results

    def _search_sync(
        self,
        query: str,
        max_results: int,
        category: Optional[str],
    ) -> List[PaperCreate]:
        """Synchronous arXiv search using v2.x Client API."""
        import arxiv

        search_query = f"{query} AND cat:{category}" if category else query
        logger.info(f"Searching arXiv: '{search_query}' (max: {max_results})")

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
            paper = PaperCreate(
                arxiv_id=_strip_version(raw_id),
                title=result.title.strip(),
                authors=[author.name for author in result.authors],
                abstract=result.summary.replace("\n", " ").strip(),
                published=result.published.isoformat(),
                categories=result.categories,
                pdf_url=result.pdf_url or "",
            )
            papers.append(paper)

        logger.info(f"Found {len(papers)} papers from arXiv")
        return papers

    def _get_by_id_sync(self, arxiv_id: str) -> Optional[PaperCreate]:
        """Synchronous single paper fetch."""
        import arxiv

        client = arxiv.Client()
        search = arxiv.Search(id_list=[arxiv_id])
        try:
            result = next(client.results(search))
            return PaperCreate(
                arxiv_id=_strip_version(arxiv_id),
                title=result.title.strip(),
                authors=[author.name for author in result.authors],
                abstract=result.summary.replace("\n", " ").strip(),
                published=result.published.isoformat(),
                categories=result.categories,
                pdf_url=result.pdf_url or "",
            )
        except StopIteration:
            logger.warning(f"Paper not found on arXiv: {arxiv_id}")
            return None

    async def search_papers(
        self,
        query: str,
        max_results: Optional[int] = None,
        category: Optional[str] = None,
    ) -> List[PaperCreate]:
        """Async search — wraps sync call in executor."""
        max_results = max_results or self.max_results
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            lambda: self._search_sync(query, max_results, category),
        )

    async def get_paper_by_id(self, arxiv_id: str) -> Optional[PaperCreate]:
        """Async single paper fetch."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            lambda: self._get_by_id_sync(arxiv_id),
        )


arxiv_service = ArxivService()
