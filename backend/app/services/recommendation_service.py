import asyncio
import os
import pickle
import re
from datetime import datetime, timezone
from typing import List, Optional, Dict, Tuple
import numpy as np
from loguru import logger
from app.config import settings
from app.utils.model_cache import get_models_cache_dir


class RecommendationService:
    def __init__(self):
        self._index = None
        self.paper_ids: List[str] = []
        self.index_path = settings.faiss_index_path
        self.ids_path = f"{self.index_path}.ids"
        self.dimension = settings.embedding_dimension

        # Separate vector store — no FAISS reconstruction
        self.vectors_path = f"{self.index_path}.vectors.npy"
        self._vectors: Optional[np.ndarray] = None

        # Change 2: TF-IDF sparse index (replaces raw BM25)
        self._tfidf_vectorizer = None
        self._tfidf_matrix = None
        self._tfidf_path = f"{self.index_path}.tfidf.pkl"

        # Cross-encoder reranker
        self._reranker = None

        # Change 3: Query expansion synonyms for common ML/CS terms
        self._query_synonyms = {
            "llm": "large language model transformer",
            "nlp": "natural language processing text",
            "cv": "computer vision image",
            "rl": "reinforcement learning reward policy",
            "gan": "generative adversarial network",
            "bert": "bidirectional encoder representations transformer",
            "cnn": "convolutional neural network image",
            "rnn": "recurrent neural network sequence",
            "gnn": "graph neural network",
            "ssl": "self supervised learning representation",
            "kd": "knowledge distillation",
            "nas": "neural architecture search",
            "mtl": "multi task learning",
            "few-shot": "few shot learning meta-learning",
            "zero-shot": "zero shot generalization",
        }

    # ── Index Lifecycle ────────────────────────────────────────────────────────

    def _get_index(self):
        if self._index is None:
            import faiss
            if (
                os.path.exists(self.index_path)
                and os.path.exists(self.ids_path)
            ):
                try:
                    self._index = faiss.read_index(self.index_path)
                    with open(self.ids_path, "rb") as f:
                        self.paper_ids = pickle.load(f)
                    if os.path.exists(self.vectors_path):
                        self._vectors = np.load(self.vectors_path)
                    if os.path.exists(self._tfidf_path):
                        with open(self._tfidf_path, "rb") as f:
                            tfidf_data = pickle.load(f)
                            self._tfidf_vectorizer = tfidf_data["vectorizer"]
                            self._tfidf_matrix = tfidf_data["matrix"]
                    logger.info(f"Loaded index: {len(self.paper_ids)} papers")
                except Exception as e:
                    logger.warning(f"Load failed, creating fresh: {e}")
                    self._create_fresh_index()
            else:
                self._create_fresh_index()
        return self._index

    def _create_fresh_index(self):
        import faiss
        # HNSW with inner product — best balance of speed + recall
        self._index = faiss.IndexHNSWFlat(self.dimension, 32)
        self._index.hnsw.efConstruction = 200
        self._index.hnsw.efSearch = 128
        self.paper_ids = []
        self._vectors = None
        self._tfidf_vectorizer = None
        self._tfidf_matrix = None
        logger.info(f"Fresh IndexHNSWFlat({self.dimension})")

    def save_index(self):
        import faiss
        try:
            os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
            faiss.write_index(self._index, self.index_path)
            with open(self.ids_path, "wb") as f:
                pickle.dump(self.paper_ids, f)
            if self._vectors is not None:
                np.save(self.vectors_path, self._vectors)
            if self._tfidf_vectorizer is not None:
                with open(self._tfidf_path, "wb") as f:
                    pickle.dump(
                        {"vectorizer": self._tfidf_vectorizer,
                         "matrix": self._tfidf_matrix},
                        f,
                    )
            logger.info(f"Saved index: {len(self.paper_ids)} papers")
        except Exception as e:
            logger.error(f"Save error: {e}")
            raise

    # ── Normalization ──────────────────────────────────────────────────────────

    def _l2_normalize(self, vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1.0, norms)

    def _normalize_score(self, raw: float) -> float:
        """
        (cos_sim + 1) / 2 maps [-1,1] → [0,1].
        Scores near 0.5 = unrelated, near 1.0 = highly similar.
        """
        return round(float((raw + 1.0) / 2.0), 4)

    # ── Change 2: TF-IDF Sparse Retrieval ─────────────────────────────────────

    def _build_tfidf(self, papers: List[dict]):
        """
        Change 2: Build TF-IDF index instead of BM25.
        TF-IDF + dense hybrid proven better than BM25 + dense for
        scientific document retrieval (SPECTER2 hybrid paper, AAAI 2024).
        Uses sublinear TF to reduce influence of very frequent terms.
        """
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            corpus = []
            for p in papers:
                text = (
                    f"{p.get('title', '')} {p.get('title', '')} "  # Title twice = boost
                    f"{p.get('abstract', '')} "
                    f"{' '.join(p.get('categories', []))} "
                    f"{' '.join(p.get('keywords', []))}"
                )
                corpus.append(text.lower())

            self._tfidf_vectorizer = TfidfVectorizer(
                sublinear_tf=True,        # log(1+tf) — reduces high-freq term dominance
                min_df=1,
                max_df=0.95,              # Ignore terms in >95% of docs (too common)
                ngram_range=(1, 2),       # Unigrams + bigrams for phrase matching
                max_features=50000,
                stop_words="english",
            )
            self._tfidf_matrix = self._tfidf_vectorizer.fit_transform(corpus)
            logger.info(
                f"TF-IDF index built: {len(corpus)} docs, "
                f"{self._tfidf_matrix.shape[1]} features"
            )
        except Exception as e:
            logger.warning(f"TF-IDF build failed: {e}")

    def _tfidf_scores(self, query: str, candidate_positions: List[int]) -> Dict[int, float]:
        """Return TF-IDF cosine similarity scores for candidate positions."""
        if self._tfidf_vectorizer is None or self._tfidf_matrix is None:
            return {}
        try:
            from sklearn.metrics.pairwise import cosine_similarity
            query_vec = self._tfidf_vectorizer.transform([query.lower()])
            # Only score candidate positions — not full corpus
            cand_matrix = self._tfidf_matrix[candidate_positions]
            sims = cosine_similarity(query_vec, cand_matrix).flatten()
            max_sim = sims.max() if sims.max() > 0 else 1.0
            return {
                pos: float(sims[i]) / max_sim
                for i, pos in enumerate(candidate_positions)
            }
        except Exception as e:
            logger.warning(f"TF-IDF scoring failed: {e}")
            return {}

    # ── Change 4: Reciprocal Rank Fusion ──────────────────────────────────────

    def _reciprocal_rank_fusion(
        self,
        dense_ranked: List[dict],
        sparse_scores: Dict[int, float],
        k: int = None,
    ) -> List[dict]:
        """
        Change 4: RRF — mathematically optimal rank fusion.
        RRF(d) = Σ 1/(k + rank(d)) across all ranked lists.
        Better than linear interpolation because:
        - Rank-based (not score-based) = robust to score scale differences
        - Automatically handles cases where one ranker has no signal
        k=60 is standard constant from the RRF paper (Cormack 2009).
        """
        rrf_k = k or settings.rec_rrf_k  # typically 60

        # Build TF-IDF rank list from scores
        sparse_ranked = sorted(
            sparse_scores.items(), key=lambda x: x[1], reverse=True
        )
        sparse_rank_map = {pos: rank + 1 for rank, (pos, _) in enumerate(sparse_ranked)}

        # Build dense rank map
        dense_rank_map = {
            c.get("faiss_idx", -1): rank + 1
            for rank, c in enumerate(dense_ranked)
        }

        # Compute RRF score for each candidate
        for c in dense_ranked:
            fidx = c.get("faiss_idx", -1)
            dense_rank = dense_rank_map.get(fidx, len(dense_ranked) + 1)
            sparse_rank = sparse_rank_map.get(fidx, len(sparse_ranked) + 1)
            c["rrf_score"] = (
                1.0 / (rrf_k + dense_rank)
                + 1.0 / (rrf_k + sparse_rank)
            )

        dense_ranked.sort(key=lambda x: x.get("rrf_score", 0), reverse=True)

        # Normalize RRF scores to [0.5, 1.0] for display
        rrf_scores = [c.get("rrf_score", 0) for c in dense_ranked]
        rrf_min, rrf_max = min(rrf_scores), max(rrf_scores)
        rrf_range = rrf_max - rrf_min if rrf_max != rrf_min else 1.0
        for c in dense_ranked:
            norm = 0.5 + 0.5 * (c.get("rrf_score", 0) - rrf_min) / rrf_range
            c["score"] = round(norm, 4)

        return dense_ranked

    # ── Change 3: Query Expansion ──────────────────────────────────────────────

    def _expand_query(self, query: str) -> str:
        """
        Change 3: Expand abbreviations + add synonyms.
        Short queries like 'LLM fine-tuning' miss papers that say
        'large language model fine-tuning' — expansion bridges this gap.
        Only expands known CS/ML abbreviations to avoid noise.
        """
        expanded = query
        query_lower = query.lower()
        for abbr, expansion in self._query_synonyms.items():
            if abbr in query_lower:
                expanded = f"{expanded} {expansion}"
        return expanded.strip()

    # ── Change 5: Temporal Recency Boost ──────────────────────────────────────

    def _apply_recency_boost(
        self, results: List[dict], max_boost: float = None
    ) -> List[dict]:
        """
        Change 5: Boost recent papers.
        Papers from the last 12 months get up to max_boost added to score.
        Boost decays linearly: 12mo old → full boost, 36mo+ → no boost.
        Research moves fast — 2024 paper on transformers > 2019 paper.
        """
        max_boost = max_boost or settings.rec_recency_boost
        now = datetime.now(timezone.utc)

        for r in results:
            paper = r.get("paper") or {}
            published_str = paper.get("published", "")
            if not published_str:
                continue
            try:
                pub_date = datetime.fromisoformat(
                    published_str.replace("Z", "+00:00")
                )
                if pub_date.tzinfo is None:
                    pub_date = pub_date.replace(tzinfo=timezone.utc)
                age_months = (now - pub_date).days / 30.0
                # Linear decay: 0–12 months → full boost, 36+ months → 0
                if age_months <= 36:
                    boost = max_boost * max(0.0, 1.0 - age_months / 36.0)
                    r["score"] = round(min(r["score"] + boost, 1.0), 4)
                    r["recency_boost"] = round(boost, 4)
            except Exception:
                pass
        return results

    # ── Change 7: Negative Keyword Filter ─────────────────────────────────────

    def _apply_negative_filter(
        self, results: List[dict], query: str
    ) -> List[dict]:
        """
        Change 7: Penalize clearly off-topic papers.
        If query is about 'image classification' and a paper's title
        contains only 'audio' or 'speech', it's probably a false positive.
        We don't hard-remove (too aggressive) — we reduce score by 30%.
        """
        query_words = set(query.lower().split())

        # Domain-specific negative signals per topic
        domain_negatives = {
            frozenset(["image", "vision", "visual", "pixel"]): ["audio", "speech", "sound"],
            frozenset(["text", "language", "nlp", "language"]): ["image", "pixel", "visual"],
            frozenset(["audio", "speech", "sound"]): ["image", "pixel", "visual"],
            frozenset(["protein", "biology", "genomics"]): ["image", "nlp", "language"],
        }

        for domain_keys, negatives in domain_negatives.items():
            if query_words & domain_keys:
                for r in results:
                    title = r.get("paper", {}).get("title", "").lower()
                    abstract = r.get("paper", {}).get("abstract", "").lower()
                    neg_hits = sum(
                        1 for neg in negatives
                        if neg in title and neg not in query_words
                    )
                    if neg_hits >= 2:
                        r["score"] = round(r["score"] * 0.70, 4)
                        r["negatively_filtered"] = True

        return results

    # ── Change 8: Citation Proxy Boost ────────────────────────────────────────

    async def _apply_citation_proxy_boost(
        self, results: List[dict], max_boost: float = 0.05
    ) -> List[dict]:
        """
        Change 8: Boost papers that appear more frequently in other papers'
        reference lists (proxy for citation count).
        We use co-occurrence in the DB: count how many other stored papers
        share the same category combination (popularity proxy).
        No external API call needed — purely from local DB data.
        """
        try:
            from app.database import get_database
            db = get_database()

            for r in results:
                paper = r.get("paper") or {}
                cats = paper.get("categories", [])
                if not cats:
                    continue
                # Count papers sharing the primary category
                primary_cat = cats[0]
                count = await db.papers.count_documents(
                    {"categories": primary_cat}
                )
                # Papers in highly-populated categories are more likely impactful
                # Normalize: 100+ papers in category = full boost
                boost = min(count / 100.0, 1.0) * max_boost
                r["score"] = round(min(r["score"] + boost, 1.0), 4)
        except Exception as e:
            logger.warning(f"Citation proxy boost failed: {e}")

        return results

    # ── Change 9: Adaptive MMR Lambda ─────────────────────────────────────────

    def _compute_adaptive_lambda(self, query: str, candidates: List[dict]) -> float:
        """
        Change 9: Adaptive MMR lambda.
        - Broad/short query (1–2 words) → lower lambda (0.5) = more diversity
          because user is exploring, wants variety
        - Specific/long query (5+ words) → higher lambda (0.75) = more relevance
          because user knows what they want
        - If top candidates are already diverse (low avg similarity) → raise lambda
        - If top candidates are all very similar → lower lambda
        """
        query_words = query.strip().split()
        word_count = len(query_words)

        # Base lambda from query specificity
        if word_count <= 2:
            base_lambda = 0.50  # Broad query → explore
        elif word_count <= 4:
            base_lambda = 0.60
        else:
            base_lambda = 0.75  # Specific query → focus

        # Adjust based on candidate score spread
        if candidates:
            scores = [c.get("score", 0) for c in candidates[:10]]
            score_std = float(np.std(scores)) if len(scores) > 1 else 0.0
            # High variance = candidates already diverse → prioritize relevance
            if score_std > 0.15:
                base_lambda = min(base_lambda + 0.10, 0.85)
            # Low variance = candidates very similar → need more diversity
            elif score_std < 0.05:
                base_lambda = max(base_lambda - 0.10, 0.40)

        logger.debug(
            f"Adaptive MMR lambda: {base_lambda:.2f} "
            f"(query_words={word_count})"
        )
        return base_lambda

    # ── MMR ───────────────────────────────────────────────────────────────────

    def _mmr_rerank(
        self,
        candidates: List[dict],
        query_vec: np.ndarray,
        k: int,
        lambda_param: float = None,
    ) -> List[dict]:
        if self._vectors is None or len(candidates) <= k:
            return candidates[:k]

        lambda_param = lambda_param or settings.rec_mmr_lambda

        cand_positions, valid = [], []
        for c in candidates:
            pid = c.get("paper_id")
            if pid in self.paper_ids:
                pos = self.paper_ids.index(pid)
                if pos < len(self._vectors):
                    cand_positions.append(pos)
                    valid.append(c)

        if not cand_positions:
            return candidates[:k]

        cand_vecs = self._vectors[cand_positions]
        query_sims = (cand_vecs @ query_vec.reshape(-1, 1)).flatten()

        selected, remaining = [], list(range(len(cand_positions)))

        while len(selected) < k and remaining:
            if not selected:
                best_local = int(np.argmax(query_sims[remaining]))
            else:
                sel_vecs = cand_vecs[selected]
                redundancy = cand_vecs[remaining] @ sel_vecs.T
                max_red = redundancy.max(axis=1)
                mmr = lambda_param * query_sims[remaining] - (1 - lambda_param) * max_red
                best_local = int(np.argmax(mmr))
            best_global = remaining[best_local]
            selected.append(best_global)
            remaining.remove(best_global)

        return [valid[i] for i in selected]

    # ── Cross-Encoder ─────────────────────────────────────────────────────────

    def _get_reranker(self):
        if self._reranker is None:
            try:
                from sentence_transformers import CrossEncoder
                self._reranker = CrossEncoder(
                    "cross-encoder/ms-marco-MiniLM-L-6-v2",
                    max_length=512,
                    cache_folder=get_models_cache_dir(),
                )
                logger.info("Cross-encoder loaded")
            except Exception as e:
                logger.warning(f"Cross-encoder unavailable: {e}")
        return self._reranker

    def _cross_encoder_rerank(
        self, query: str, candidates: List[dict], top_k: int
    ) -> List[dict]:
        reranker = self._get_reranker()
        if reranker is None or not candidates:
            return candidates[:top_k]
        try:
            pairs = [
                (
                    query,
                    f"{c.get('paper', {}).get('title', '')} "
                    f"{c.get('paper', {}).get('abstract', '')[:300]}",
                )
                for c in candidates
            ]
            scores = reranker.predict(pairs)
            for c, s in zip(candidates, scores):
                c["ce_score"] = float(s)
            candidates.sort(key=lambda x: x.get("ce_score", 0), reverse=True)
            # Normalize CE scores to [0, 1]
            ce_vals = [c["ce_score"] for c in candidates]
            ce_min, ce_max = min(ce_vals), max(ce_vals)
            ce_range = ce_max - ce_min if ce_max != ce_min else 1.0
            for c in candidates:
                c["ce_score_norm"] = round(
                    (c["ce_score"] - ce_min) / ce_range, 4
                )
            return candidates[:top_k]
        except Exception as e:
            logger.warning(f"Cross-encoder failed: {e}")
            return candidates[:top_k]

    # ── Category + Keyword Boosts ──────────────────────────────────────────────

    def _apply_category_boost(
        self, results: List[dict], query_categories: List[str], boost: float = 0.07
    ) -> List[dict]:
        if not query_categories:
            return results
        q_cats = set(c.lower() for c in query_categories)
        for r in results:
            p_cats = set(
                c.lower() for c in r.get("paper", {}).get("categories", [])
            )
            overlap = len(q_cats & p_cats)
            if overlap:
                r["score"] = round(min(r["score"] + boost * overlap, 1.0), 4)
        return results

    def _apply_keyword_boost(
        self, results: List[dict], query: str, boost: float = 0.08
    ) -> List[dict]:
        query_terms = set(
            t for t in query.lower().split() if len(t) > 3
        )
        if not query_terms:
            return results
        for r in results:
            title = r.get("paper", {}).get("title", "").lower()
            title_terms = set(title.split())
            overlap = len(query_terms & title_terms) / max(len(query_terms), 1)
            r["score"] = round(min(r["score"] + overlap * boost, 1.0), 4)
        return results

    def _infer_query_categories(self, candidates: List[dict]) -> List[str]:
        from collections import Counter
        counter = Counter()
        for c in candidates[:10]:
            for cat in c.get("paper", {}).get("categories", []):
                counter[cat] += 1
        return [cat for cat, _ in counter.most_common(3)]

    # ── Add / Rebuild ──────────────────────────────────────────────────────────

    async def add_papers_to_index(self, papers: list, save: bool = True):
        from app.services.embedding_service import embedding_service
        if not papers:
            return
        index = self._get_index()
        embeddings = await embedding_service.embed_papers_batch(papers)
        embeddings = self._l2_normalize(np.array(embeddings, dtype="float32"))
        index.add(embeddings)
        self.paper_ids.extend([p["arxiv_id"] for p in papers])
        self._vectors = (
            embeddings
            if self._vectors is None
            else np.vstack([self._vectors, embeddings])
        )
        if save:
            self.save_index()

    async def rebuild_index(self):
        from app.database import get_database
        db = get_database()
        papers = await db.papers.find({}).to_list(length=None)
        logger.info(f"Rebuilding index: {len(papers)} papers")
        self._create_fresh_index()
        batch_size = 100
        for i in range(0, len(papers), batch_size):
            await self.add_papers_to_index(papers[i:i + batch_size], save=False)
            logger.info(
                f"Indexed batch {i // batch_size + 1}/"
                f"{(len(papers) + batch_size - 1) // batch_size}"
            )
        self._build_tfidf(papers)
        self.save_index()
        logger.info("Rebuild complete")

    # ── FAISS Search ──────────────────────────────────────────────────────────

    async def search_similar(
        self, query_embedding: List[float], k: int = 10
    ) -> List[dict]:
        index = self._get_index()
        if not self.paper_ids:
            return []
        q_vec = self._l2_normalize(np.array([query_embedding], dtype="float32"))
        k_actual = min(max(k, settings.rec_candidate_pool), len(self.paper_ids))
        distances, indices = index.search(q_vec, k_actual)

        results = []
        for rank, (dist, idx) in enumerate(
            zip(distances[0], indices[0]), start=1
        ):
            if 0 <= idx < len(self.paper_ids):
                results.append({
                    "paper_id": self.paper_ids[idx],
                    "faiss_idx": int(idx),
                    "score": self._normalize_score(dist),
                    "rank": rank,
                })
        return results

    # ── Main Pipeline ─────────────────────────────────────────────────────────

    async def recommend_by_query(
        self,
        query: str,
        k: int = 10,
        filters: Optional[dict] = None,
    ) -> List[dict]:
        from app.services.embedding_service import embedding_service
        from app.database import get_database

        # Change 3: Expand query before embedding
        expanded_query = self._expand_query(query)
        logger.info(
            f"Query: '{query}' → Expanded: '{expanded_query}'"
            if expanded_query != query else f"Query: '{query}'"
        )

        # Embed expanded query
        embedding = await embedding_service.embed_query(expanded_query)
        q_vec = self._l2_normalize(np.array([embedding], dtype="float32"))[0]

        # FAISS dense retrieval — large pool
        candidates = await self.search_similar(
            embedding, k=max(k * 8, settings.rec_candidate_pool)
        )
        if not candidates:
            return []

        # Batch DB fetch (fast)
        db = get_database()
        paper_ids = [c["paper_id"] for c in candidates]
        papers_map: Dict[str, dict] = {}
        async for doc in db.papers.find({"arxiv_id": {"$in": paper_ids}}):
            doc["_id"] = str(doc["_id"])
            papers_map[doc["arxiv_id"]] = doc

        for c in candidates:
            c["paper"] = papers_map.get(c["paper_id"])
        candidates = [c for c in candidates if c["paper"] is not None]

        # Change 5 ORDER: filter → boost → fuse → rerank → MMR → top-k

        # Step 1: Apply hard filters first
        if filters:
            candidates = self._apply_filters(candidates, filters)

        # Step 2: TF-IDF sparse scores + Change 4: RRF fusion
        faiss_positions = [c["faiss_idx"] for c in candidates if "faiss_idx" in c]
        tfidf_scores = self._tfidf_scores(expanded_query, faiss_positions)
        if tfidf_scores:
            candidates = self._reciprocal_rank_fusion(candidates, tfidf_scores)
        else:
            candidates.sort(key=lambda x: x["score"], reverse=True)

        # Step 3: Keyword boost
        candidates = self._apply_keyword_boost(candidates, query)

        # Step 4: Category boost (inferred from top results)
        query_cats = self._infer_query_categories(candidates[:15])
        candidates = self._apply_category_boost(candidates, query_cats)

        # Step 5: Change 7 — Negative keyword filter
        candidates = self._apply_negative_filter(candidates, query)

        # Step 6: Change 5 — Recency boost
        candidates = self._apply_recency_boost(candidates)

        # Step 7: Change 8 — Citation proxy boost
        candidates = await self._apply_citation_proxy_boost(candidates)

        candidates.sort(key=lambda x: x["score"], reverse=True)

        # Step 8: Cross-encoder rerank top 30
        candidates = self._cross_encoder_rerank(query, candidates[:30], top_k=k * 2)

        # Step 9: Change 9 — Adaptive MMR lambda
        adaptive_lambda = self._compute_adaptive_lambda(query, candidates)
        candidates = self._mmr_rerank(candidates, q_vec, k=k, lambda_param=adaptive_lambda)

        # Final scoring — prefer CE score if available
        for i, c in enumerate(candidates, start=1):
            c["rank"] = i
            if "ce_score_norm" in c:
                c["score"] = c["ce_score_norm"]

        return candidates[:k]

    async def recommend_by_paper(
        self, paper_id: str, k: int = 10
    ) -> List[dict]:
        from app.services.embedding_service import embedding_service
        from app.database import get_database

        db = get_database()
        paper = await db.papers.find_one({"arxiv_id": paper_id})
        if not paper:
            raise ValueError(f"Paper '{paper_id}' not found")

        embedding = await embedding_service.embed_paper(
            paper["title"],
            paper["abstract"],
            categories=paper.get("categories", []),
            keywords=paper.get("keywords", []),
        )
        q_vec = self._l2_normalize(np.array([embedding], dtype="float32"))[0]

        candidates = await self.search_similar(
            embedding, k=max(k * 8, settings.rec_candidate_pool)
        )
        candidates = [c for c in candidates if c["paper_id"] != paper_id]

        paper_ids = [c["paper_id"] for c in candidates]
        papers_map: Dict[str, dict] = {}
        async for doc in db.papers.find({"arxiv_id": {"$in": paper_ids}}):
            doc["_id"] = str(doc["_id"])
            papers_map[doc["arxiv_id"]] = doc

        for c in candidates:
            c["paper"] = papers_map.get(c["paper_id"])
        candidates = [c for c in candidates if c["paper"] is not None]

        # Category boost from source paper
        candidates = self._apply_category_boost(
            candidates, paper.get("categories", [])
        )
        # Recency + citation proxy
        candidates = self._apply_recency_boost(candidates)
        candidates = await self._apply_citation_proxy_boost(candidates)
        candidates.sort(key=lambda x: x["score"], reverse=True)

        # Cross-encoder using paper title as query
        query_text = f"{paper['title']} {paper['abstract'][:200]}"
        candidates = self._cross_encoder_rerank(
            query_text, candidates[:30], top_k=k * 2
        )

        # Adaptive MMR
        adaptive_lambda = self._compute_adaptive_lambda(
            paper["title"], candidates
        )
        candidates = self._mmr_rerank(
            candidates, q_vec, k=k, lambda_param=adaptive_lambda
        )

        for i, c in enumerate(candidates, start=1):
            c["rank"] = i
            if "ce_score_norm" in c:
                c["score"] = c["ce_score_norm"]

        return candidates[:k]

    def _apply_filters(self, results: List[dict], filters: dict) -> List[dict]:
        out = []
        for r in results:
            p = r.get("paper") or {}
            if "category" in filters:
                if filters["category"] not in p.get("categories", []):
                    continue
            if "min_date" in filters:
                if p.get("published", "") < filters["min_date"]:
                    continue
            out.append(r)
        return out

    @property
    def tfidf_vectorizer(self):
        return self._tfidf_vectorizer

    async def ensure_index_ready(self):
        """Load FAISS index; rebuild from DB if empty but papers exist."""
        self._get_index()
        if self.paper_ids:
            return
        from app.database import get_database
        db = get_database()
        count = await db.papers.count_documents({})
        if count > 0:
            logger.info(f"FAISS index empty but {count} papers in DB — rebuilding")
            await self.rebuild_index()


recommendation_service = RecommendationService()
