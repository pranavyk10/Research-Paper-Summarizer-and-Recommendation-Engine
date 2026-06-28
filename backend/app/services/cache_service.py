# backend/app/services/cache_service.py
# ─────────────────────────────────────────────────────────────────────────────
# Phase 2 Change 14: Centralized cache service.
#
# Two-layer caching strategy:
#   Layer 1 — In-memory LRU dict (_mem_cache):
#       Fastest path (~0ms). Lives only for the process lifetime.
#       Eviction: LRU with MAX_MEM_ENTRIES cap.
#
#   Layer 2 — MongoDB search_cache collection (TTL = 1 hour):
#       Survives server restarts. Auto-expires via MongoDB TTL index.
#
# Read path:  mem_cache → mongo_cache → arXiv API
# Write path: arXiv API → mongo_cache + mem_cache
#
# Also contains:
#   compute_faithfulness_score() — NLI entailment check for hallucination
#   detection. Loaded lazily. Used by summarization_service in Phase 3.
# ─────────────────────────────────────────────────────────────────────────────

import time
from collections import OrderedDict
from typing import Any, List, Optional, Tuple

from loguru import logger

from app.config import settings
from app.utils.model_cache import get_models_cache_dir

MAX_MEM_ENTRIES = 200
_NLI_MODEL_NAME = "cross-encoder/nli-deberta-v3-small"


class CacheService:

    def __init__(self):
        # OrderedDict as LRU: oldest at front, newest at back.
        # _mem_cache[key] = (papers_list, timestamp_float)
        self._mem_cache: OrderedDict = OrderedDict()
        self._nli_pipeline = None

    # ── Tier-1: In-Memory LRU ─────────────────────────────────────────────────

    def _mem_get(self, key: str) -> Optional[List[dict]]:
        if key not in self._mem_cache:
            return None
        papers, ts = self._mem_cache[key]
        self._mem_cache.move_to_end(key)
        logger.debug(f"[MEM] HIT: '{key}' ({len(papers)} papers, age={time.time()-ts:.0f}s)")
        return papers

    def _mem_set(self, key: str, papers: List[dict]) -> None:
        self._mem_cache[key] = (papers, time.time())
        self._mem_cache.move_to_end(key)
        if len(self._mem_cache) > MAX_MEM_ENTRIES:
            evicted, _ = self._mem_cache.popitem(last=False)
            logger.debug(f"[MEM] LRU evict: '{evicted}'")

    def _mem_delete(self, key: str) -> bool:
        return self._mem_cache.pop(key, None) is not None

    def clear_memory_cache(self) -> int:
        count = len(self._mem_cache)
        self._mem_cache.clear()
        logger.info(f"[MEM] Cleared {count} entries")
        return count

    # ── Tier-2: MongoDB (via database.py helpers) ─────────────────────────────

    @staticmethod
    async def _mongo_get(key: str) -> Optional[List[dict]]:
        from app.database import get_cached_search
        return await get_cached_search(key)

    @staticmethod
    async def _mongo_set(key: str, papers: List[Any]) -> None:
        from app.database import set_cached_search
        await set_cached_search(key, papers)

    # ── Public Interface ──────────────────────────────────────────────────────

    async def get(self, key: str) -> Optional[List[dict]]:
        """
        Two-tier lookup: memory → MongoDB.
        On MongoDB hit, repopulates memory cache for subsequent calls.
        Returns None on complete miss.
        """
        result = self._mem_get(key)
        if result is not None:
            return result

        result = await self._mongo_get(key)
        if result is not None:
            self._mem_set(key, result)   # warm memory cache
            return result

        return None

    async def set(self, key: str, papers: List[Any]) -> None:
        """
        Write to both tiers. MongoDB failure is non-fatal — logged as warning,
        never propagated. A cache write must never break the main request.
        """
        serialized = []
        for p in papers:
            if hasattr(p, "model_dump"):
                serialized.append(p.model_dump())
            elif hasattr(p, "dict"):
                serialized.append(p.dict())
            else:
                serialized.append(dict(p))

        self._mem_set(key, serialized)
        await self._mongo_set(key, serialized)

    async def invalidate(self, key: str) -> bool:
        """Remove a key from both tiers. Returns True if memory tier had it."""
        from app.database import invalidate_cached_search
        mem_hit = self._mem_delete(key)
        await invalidate_cached_search(key)
        return mem_hit

    async def clear_all(self) -> Tuple[int, int]:
        """Clear both tiers. Returns (mem_cleared, mongo_cleared)."""
        from app.database import clear_all_cache
        mem_count = self.clear_memory_cache()
        mongo_count = await clear_all_cache()
        return mem_count, mongo_count

    # ── Faithfulness Scoring (Phase 3 prereq, callable now) ──────────────────

    def _get_nli_pipeline(self):
        """Lazy-load NLI cross-encoder. ~85MB, CPU-only, loaded once."""
        if self._nli_pipeline is None:
            try:
                from transformers import pipeline
                logger.info(f"Loading NLI model: {_NLI_MODEL_NAME}")
                self._nli_pipeline = pipeline(
                    "text-classification",
                    model=_NLI_MODEL_NAME,
                    device=-1,      # CPU always — fast enough at 85MB
                    top_k=None,     # return all label scores
                    model_kwargs={"cache_dir": get_models_cache_dir()},
                )
                logger.info("NLI model loaded (faithfulness scoring ready)")
            except Exception as e:
                logger.warning(f"NLI model load failed: {e}")
                self._nli_pipeline = False   # sentinel: tried and failed
        return self._nli_pipeline if self._nli_pipeline else None

    def compute_faithfulness_score(
        self,
        summary: str,
        source_text: str,
    ) -> Tuple[float, str]:
        """
        Score how faithful a summary is to its source using NLI entailment.

        Premise  = source_text (truncated to 1500 chars)
        Hypothesis = summary   (truncated to 500 chars)

        The model classifies whether the source ENTAILS the summary.
        High contradiction score → likely hallucination.

        Returns:
            (score: float 0–1, label: "High" | "Medium" | "Low")
            Falls back to (1.0, "High") if model unavailable — conservative
            so we never suppress a valid summary due to a load failure.
        """
        pipeline = self._get_nli_pipeline()
        if pipeline is None:
            return 1.0, "High"

        try:
            premise = source_text[:1500]
            hypothesis = summary[:500]

            result = pipeline(
                {"text": premise, "text_pair": hypothesis},
                truncation=True,
                max_length=512,
            )

            # Single input: [[{label, score}, ...]] ; batched: list of lists
            labels = result
            if labels and isinstance(labels[0], list):
                labels = labels[0]

            scores = {}
            for item in labels:
                if isinstance(item, dict) and "label" in item:
                    scores[str(item["label"]).upper()] = float(item["score"])
            entailment_score = scores.get("ENTAILMENT", 0.0)

            if entailment_score >= 0.70:
                label = "High"
            elif entailment_score >= 0.40:
                label = "Medium"
            else:
                label = "Low"

            logger.debug(
                f"Faithfulness: {entailment_score:.3f} ({label}) | "
                f"CONTRADICTION={scores.get('CONTRADICTION', 0):.3f}"
            )
            return round(entailment_score, 4), label

        except Exception as e:
            logger.warning(f"Faithfulness scoring error: {e}")
            return 1.0, "High"

    # ── Stats ─────────────────────────────────────────────────────────────────

    async def get_stats(self) -> dict:
        """Return cache stats for a health/admin endpoint."""
        from app.database import get_database
        database = get_database()
        mongo_count = await database["search_cache"].count_documents({})
        return {
            "mem_cache_entries": len(self._mem_cache),
            "mem_cache_max": MAX_MEM_ENTRIES,
            "mongo_cache_entries": mongo_count,
            "nli_model_loaded": bool(self._nli_pipeline),
            "ttl_seconds": settings.cache_ttl_seconds,
        }


cache_service = CacheService()