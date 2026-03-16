import asyncio
import re
from typing import List, Optional
import numpy as np
from loguru import logger
from app.config import settings


class EmbeddingService:
    def __init__(self):
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading embedding model: {settings.embedding_model}")
            # all-mpnet-base-v2: 768-dim, best general + scientific retrieval
            self._model = SentenceTransformer(settings.embedding_model)
            logger.info("Embedding model loaded")
        return self._model

    def _extract_key_sentences(self, abstract: str, top_n: int = 5) -> str:
        """
        Change 6: Sentence-level scoring.
        Extract the most informative sentences from abstract using TF-IDF scoring.
        Research shows selecting key sentences > using full abstract for embedding.
        Avoids diluting the embedding with boilerplate intro sentences.
        """
        sentences = re.split(r'(?<=[.!?])\s+', abstract.strip())
        if len(sentences) <= top_n:
            return abstract

        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            import numpy as np

            # Score sentences by TF-IDF informativeness
            vectorizer = TfidfVectorizer(stop_words='english', max_features=500)
            tfidf_matrix = vectorizer.fit_transform(sentences)
            # Sum TF-IDF weights per sentence = sentence importance score
            scores = np.asarray(tfidf_matrix.sum(axis=1)).flatten()
            top_indices = sorted(
                np.argsort(scores)[-top_n:].tolist()
            )  # Keep original order
            return " ".join(sentences[i] for i in top_indices)
        except Exception:
            return abstract  # Fallback to full abstract

    def _build_paper_text(self, paper: dict) -> str:
        """
        Rich input: title + key abstract sentences + categories + keywords.
        Change 6: Use key sentences not full abstract.
        """
        title = paper.get("title", "").strip()
        abstract = paper.get("abstract", "").strip()
        categories = " ".join(paper.get("categories", []))
        keywords = " ".join(paper.get("keywords", []))

        # Extract most informative sentences from abstract
        key_abstract = self._extract_key_sentences(abstract, top_n=5)

        parts = [f"Title: {title}"]
        if key_abstract:
            parts.append(f"Abstract: {key_abstract}")
        if categories:
            parts.append(f"Categories: {categories}")
        if keywords:
            parts.append(f"Keywords: {keywords}")

        return " | ".join(parts)

    def _encode_sync(self, texts: List[str], batch_size: int = 16) -> np.ndarray:
        model = self._get_model()
        # all-mpnet-base-v2 is larger — smaller batch to avoid OOM on CPU
        return model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_tensor=False,
            normalize_embeddings=True,
        )

    async def _encode_async(self, texts: List[str], batch_size: int = 16) -> np.ndarray:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, lambda: self._encode_sync(texts, batch_size)
        )

    async def embed_paper(
        self,
        title: str,
        abstract: str,
        categories: List[str] = None,
        keywords: List[str] = None,
    ) -> List[float]:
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
        Prefix with 'query:' for asymmetric retrieval with mpnet.
        Asymmetric = query style differs from document style.
        """
        text = f"query: {query}"
        embeddings = await self._encode_async([text])
        return embeddings[0].tolist()

    async def embed_papers_batch(self, papers: list) -> np.ndarray:
        if not papers:
            return np.array([])
        texts = [self._build_paper_text(p) for p in papers]
        logger.info(f"Batch embedding {len(texts)} papers with mpnet")
        return await self._encode_async(texts, batch_size=16)


embedding_service = EmbeddingService()
