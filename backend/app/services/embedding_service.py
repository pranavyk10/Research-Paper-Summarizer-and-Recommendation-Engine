# ─────────────────────────────────────────────────────────────────────────────
# Phase 3 Change 10: SPECTER2 + GPU
#
# SPECTER2 (allenai/specter2_base) replaces all-mpnet-base-v2.
# Why: Purpose-built for scientific paper retrieval. Trained on citation graphs
# from Semantic Scholar — it understands that "attention mechanism" and
# "transformer self-attention" are related in a way that a generic sentence
# encoder does not.
#
# Key implementation notes:
#   - specter2_base is a standard SentenceTransformer — no special adapter
#     needed (the full specter2 with adapters requires adapter loading; the
#     base model works directly with SentenceTransformer).
#   - Output dim = 768. Zero FAISS index schema changes.
#   - SPECTER2 does NOT use an asymmetric query prefix. Both queries and
#     documents are encoded the same way (symmetric retrieval). The old
#     "query: {text}" prefix was mpnet-specific — removed here.
#   - Batch size: 64 on GPU (RTX 3050, 4GB — SPECTER2_base is ~200MB,
#     leaves 3.8GB for activations), 16 on CPU.
#   - After batch encoding: torch.cuda.empty_cache() frees intermediate
#     activation buffers so VRAM is available for flan-t5-large.
# ─────────────────────────────────────────────────────────────────────────────

import asyncio
import re
from typing import List, Optional

import numpy as np
from loguru import logger

from app.config import settings
from app.utils.model_cache import get_models_cache_dir


def _log_gpu_memory(label: str) -> None:
    """Log current VRAM usage after a model load or encode call."""
    try:
        import torch
        if torch.cuda.is_available():
            allocated_mb = torch.cuda.memory_allocated() / 1e6
            reserved_mb = torch.cuda.memory_reserved() / 1e6
            logger.info(
                f"[VRAM] {label}: "
                f"allocated={allocated_mb:.0f} MB, reserved={reserved_mb:.0f} MB"
            )
    except Exception:
        pass   # Never crash on a logging call


class EmbeddingService:

    def __init__(self):
        self._model = None
        self.device, self.batch_size = self._resolve_device_and_batch_size()

    def _resolve_device_and_batch_size(self) -> tuple[str, int]:
        """Use CUDA when available; otherwise fall back to CPU automatically."""
        try:
            import torch

            requested = (settings.embedding_device or "cuda").lower()
            if requested.startswith("cuda") and torch.cuda.is_available():
                return requested, settings.embedding_batch_size

            if requested.startswith("cuda"):
                logger.warning(
                    "embedding_device is set to CUDA but PyTorch has no CUDA support "
                    "— falling back to CPU for embeddings"
                )
            return "cpu", min(settings.embedding_batch_size, 16)
        except ImportError:
            return "cpu", 16

    # ── Model Loading ─────────────────────────────────────────────────────────

    def _get_model(self):
        """
        Lazy-load SPECTER2 on the configured device.
        Called once per process lifetime — model stays loaded in RAM/VRAM.
        """
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            logger.info(
                f"Loading embedding model: {settings.embedding_model} "
                f"on device='{self.device}'"
            )
            # Phase 3 Change 10: pass device explicitly.
            # SentenceTransformer accepts "cuda", "cuda:0", or "cpu".
            self._model = SentenceTransformer(
                settings.embedding_model,
                device=self.device,
                cache_folder=get_models_cache_dir(),
            )
            logger.info(
                f"Embedding model loaded: {settings.embedding_model} | "
                f"dim={self._model.get_sentence_embedding_dimension()} | "
                f"device={self.device}"
            )
            # Log VRAM after load to confirm it fits.
            _log_gpu_memory(f"after loading {settings.embedding_model}")
        return self._model

    def get_model(self):
        return self._get_model()

    @property
    def model(self):
        return self._model

    # ── Text Construction ─────────────────────────────────────────────────────

    def _extract_key_sentences(self, abstract: str, top_n: int = 5) -> str:
        """
        Extract the most informative sentences from an abstract using TF-IDF scoring.
        Selecting key sentences > using the full abstract because:
        - Boilerplate opener sentences ("In this paper, we...") dilute the embedding
        - TF-IDF finds sentences with high information density (rare, specific terms)
        Falls back to the full abstract on any error.
        """
        sentences = re.split(r"(?<=[.!?])\\s+", abstract.strip())
        if len(sentences) <= top_n:
            return abstract

        try:
            from sklearn.feature_extraction.text import TfidfVectorizer

            vectorizer = TfidfVectorizer(stop_words="english", max_features=500)
            tfidf_matrix = vectorizer.fit_transform(sentences)
            scores = np.asarray(tfidf_matrix.sum(axis=1)).flatten()
            top_indices = sorted(np.argsort(scores)[-top_n:].tolist())
            return " ".join(sentences[i] for i in top_indices)
        except Exception:
            return abstract

    def _build_paper_text(self, paper: dict) -> str:
        """
        Construct the text string fed to SPECTER2 for a paper.
        Format: "Title: ... | Abstract: ... | Categories: ... | Keywords: ..."
        Title is the most discriminative field — always included first.
        SPECTER2 was trained on title+abstract pairs, so this format aligns
        with its pre-training distribution.
        """
        title = paper.get("title", "").strip()
        abstract = paper.get("abstract", "").strip()
        categories = " ".join(paper.get("categories", []))
        keywords = " ".join(paper.get("keywords", []))

        key_abstract = self._extract_key_sentences(abstract, top_n=5)

        parts = [f"Title: {title}"]
        if key_abstract:
            parts.append(f"Abstract: {key_abstract}")
        if categories:
            parts.append(f"Categories: {categories}")
        if keywords:
            parts.append(f"Keywords: {keywords}")

        return " | ".join(parts)

    # ── Encoding ──────────────────────────────────────────────────────────────

    def _encode_sync(self, texts: List[str], batch_size: int = None) -> np.ndarray:
        """
        Synchronous encode — runs in executor so it never blocks the event loop.
        batch_size defaults to self.batch_size (64 GPU / 16 CPU).
        normalize_embeddings=True: L2 normalizes output so FAISS inner product
        equals cosine similarity (required for HNSW index correctness).
        """
        model = self._get_model()
        effective_batch = batch_size or self.batch_size
        return model.encode(
            texts,
            batch_size=effective_batch,
            show_progress_bar=False,
            convert_to_tensor=False,
            normalize_embeddings=True,
        )

    async def _encode_async(self, texts: List[str], batch_size: int = None) -> np.ndarray:
        """Async wrapper — offloads CPU/GPU work to thread executor."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, lambda: self._encode_sync(texts, batch_size)
        )

    # ── Public API ────────────────────────────────────────────────────────────

    async def embed_paper(
        self,
        title: str,
        abstract: str,
        categories: List[str] = None,
        keywords: List[str] = None,
    ) -> List[float]:
        """Embed a single paper. Returns a 768-dim float list."""
        paper = {
            "title": title,
            "abstract": abstract,
            "categories": categories or [],
            "keywords": keywords or [],
        }
        text = self._build_paper_text(paper)
        embeddings = await self._encode_async([text])
        return embeddings[0].tolist()

    async def embed_query(self, query: str) -> List[float]:
        """
        Embed a search/recommendation query.

        Phase 3 Change 10 — SPECTER2 query encoding note:
        The full SPECTER2 model uses adapter modules for asymmetric retrieval
        (separate query and document adapters). specter2_base does NOT have
        adapters — it uses symmetric encoding, meaning queries and documents
        are encoded the same way.
        Therefore: NO "query:" prefix here. Using a prefix on specter2_base
        actually degrades retrieval quality because it was not trained that way.
        The old "query: {text}" prefix was specific to all-mpnet-base-v2.
        """
        embeddings = await self._encode_async([query])
        return embeddings[0].tolist()

    async def embed_papers_batch(self, papers: list) -> np.ndarray:
        """
        Batch embed multiple papers. Used by recommendation_service.rebuild_index()
        and populate_data.py.

        Phase 3 Change 10:
        - Uses self.batch_size (64 on GPU) instead of hardcoded 16
        - Calls torch.cuda.empty_cache() after encoding to free intermediate
          activation buffers. This matters because:
          * A batch of 64 papers at 512 tokens = large activation tensors
          * Freeing them makes VRAM available for flan-t5-large
          * empty_cache() only frees the CUDA allocator cache, not loaded model weights
        """
        if not papers:
            return np.array([])

        texts = [self._build_paper_text(p) for p in papers]
        logger.info(
            f"Batch embedding {len(texts)} papers | "
            f"model={settings.embedding_model} | "
            f"batch_size={self.batch_size} | device={self.device}"
        )

        embeddings = await self._encode_async(texts, batch_size=self.batch_size)

        # Phase 3 Change 10: free VRAM after large batch encode
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                _log_gpu_memory("after embed_papers_batch")
        except Exception:
            pass

        return embeddings


# Module-level singleton
embedding_service = EmbeddingService()

