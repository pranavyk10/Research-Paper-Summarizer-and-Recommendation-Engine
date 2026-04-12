import asyncio
import concurrent.futures
import re
import time
from typing import Optional, Dict

import torch
from loguru import logger

from app.config import settings


# ── Faithfulness labels ───────────────────────────────────────────────────────

_FAITHFULNESS_THRESHOLDS = {
    "High": 0.75,
    "Medium": 0.55,
}

def _score_to_label(score: float) -> str:
    if score >= _FAITHFULNESS_THRESHOLDS["High"]:
        return "High"
    if score >= _FAITHFULNESS_THRESHOLDS["Medium"]:
        return "Medium"
    return "Low — verify manually"


class SummarizationService:

    def __init__(self):
        self._tokenizer = None
        self._model = None
        self._pipeline = None
        self._nli_model = None      # Loaded lazily for faithfulness scoring

    # ── Pipeline Loading ──────────────────────────────────────────────────────

    def _get_pipeline(self):
        """
        Load bart-large-cnn on CPU with dynamic int8 quantization.

        Phase 3 Change 13A:
          After load, assert the model name contains "bart" to catch any
          config regression (e.g., someone accidentally setting
          summarization_model back to distilbart-cnn-12-6).

        CPU quantization:
          Dynamic quantization converts Linear layer weights to int8 at
          inference time. For BART, this gives ~1.4× speedup with
          negligible quality loss. BART runs on CPU because the RTX 3050\'s
          4GB VRAM is reserved for SPECTER2 (200MB) + flan-t5-large (1.5GB).
        """
        if self._pipeline is None:
            from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM

            logger.info(f"Loading summarization model: {settings.summarization_model}")

            # Phase 3 Change 13A: verify correct model before spending load time
            assert "bart" in settings.summarization_model.lower(), (
                f"Wrong summarization model in config: \'{settings.summarization_model}\'. "
                f"Expected a BART model (e.g., facebook/bart-large-cnn). "
                f"Fix settings.summarization_model in config.py."
            )

            self._tokenizer = AutoTokenizer.from_pretrained(settings.summarization_model)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(settings.summarization_model)

            # CPU-only: apply dynamic int8 quantization
            self._model = torch.quantization.quantize_dynamic(
                self._model, {torch.nn.Linear}, dtype=torch.qint8
            )
            logger.info("Applied dynamic quantization (int8 Linear layers — CPU speedup)")

            # device=-1 forces CPU (do not put BART on GPU — VRAM is reserved for flan-t5)
            self._pipeline = pipeline(
                "summarization",
                model=self._model,
                tokenizer=self._tokenizer,
                device=-1,   # CPU
            )

            logger.info(
                f"Summarization model loaded: {settings.summarization_model} on CPU (quantized int8)"
            )

        return self._pipeline, self._tokenizer

    # ── NLI Faithfulness Model ────────────────────────────────────────────────

    def _get_nli_model(self):
        """
        Lazy-load the NLI faithfulness scorer.
        Model: cross-encoder/nli-deberta-v3-small (~85 MB, CPU-only)
        Labels: ["contradiction", "entailment", "neutral"] (order varies by config)
        Called only from compute_faithfulness() — does not block summarization.
        """
        if self._nli_model is None:
            from sentence_transformers import CrossEncoder
            logger.info("Loading NLI faithfulness model: cross-encoder/nli-deberta-v3-small")
            # This CrossEncoder outputs logits for 3 classes; we want "entailment"
            self._nli_model = CrossEncoder(
                "cross-encoder/nli-deberta-v3-small",
                num_labels=3,
                max_length=512,
                device="cpu",   # Always CPU — lightweight model, ~0.3s per call
            )
            logger.info("NLI faithfulness model loaded")
        return self._nli_model

    # ── Phase 3 Change 13B: Semantic Chunking ────────────────────────────────

    def _semantic_chunk(self, text: str, max_tokens: int = 900) -> list:
        """
        Split text into chunks that respect paragraph and section boundaries.

        Strategy:
          1. First, try splitting on section headings (Abstract, Introduction,
             Methods, Results, Discussion, Conclusion, Related Work).
             These are found in arXiv HTML-extracted text as capitalized lines.
          2. Within each section, split further on double newlines (paragraph breaks).
          3. Pack whole paragraphs greedily into 900-token budget chunks.
             Once adding the next paragraph would exceed the budget, start a new chunk.
          4. NO overlap between chunks. Overlap helps in RAG retrieval (finding
             relevant passages) but hurts summarization (the same sentence appears
             in two consecutive chunk summaries → gets double-weighted in the merge).
          5. Cap at 15 chunks. Beyond 15, the merged summary quality degrades more
             from noise in late chunks than it gains from additional coverage.

        Returns: list of text strings (each ≤ max_tokens tokens)
        """
        _, tokenizer = self._get_pipeline()

        # Step 1: Split on major section headings
        # These headings appear in arXiv HTML text as standalone capitalized lines
        section_pattern = re.compile(
            r"(?m)^\\s*"
            r"(Abstract|Introduction|Related Work|Background|"
            r"Method(?:s|ology)?|Experiment(?:s|al Setup)?|"
            r"Result(?:s|s and Discussion)?|Discussion|"
            r"Conclusion(?:s)?|Acknowledgment(?:s)?|References?)"
            r"\\s*$",
            re.IGNORECASE,
        )
        # Split and filter — keep non-empty sections
        raw_sections = section_pattern.split(text)
        sections = [s.strip() for s in raw_sections if s and s.strip()]

        # Step 2: Within each section, split on paragraph breaks (≥2 newlines)
        paragraphs = []
        for section in sections:
            paras = re.split(r"\\n{2,}", section)
            paragraphs.extend([p.strip() for p in paras if p.strip()])

        if not paragraphs:
            # Fallback: treat entire text as one paragraph
            paragraphs = [text.strip()]

        # Step 3: Pack paragraphs greedily into max_tokens-sized chunks (NO overlap)
        chunks = []
        current_parts = []
        current_tokens = 0

        for para in paragraphs:
            para_tokens = len(tokenizer.encode(para, add_special_tokens=False))

            # If a single paragraph exceeds max_tokens, sentence-split it
            if para_tokens > max_tokens:
                # Flush current chunk first
                if current_parts:
                    chunks.append(" ".join(current_parts))
                    current_parts, current_tokens = [], 0
                # Hard-split oversized paragraph by sentences
                sentences = re.split(r"(?<=[.!?])\\s+", para)
                sent_parts, sent_tokens = [], 0
                for sent in sentences:
                    s_tok = len(tokenizer.encode(sent, add_special_tokens=False))
                    if sent_tokens + s_tok > max_tokens and sent_parts:
                        chunks.append(" ".join(sent_parts))
                        sent_parts, sent_tokens = [], 0
                    sent_parts.append(sent)
                    sent_tokens += s_tok
                if sent_parts:
                    chunks.append(" ".join(sent_parts))
                continue

            if current_tokens + para_tokens > max_tokens and current_parts:
                # Budget exceeded — flush current chunk
                chunks.append(" ".join(current_parts))
                current_parts, current_tokens = [], 0

            current_parts.append(para)
            current_tokens += para_tokens

        # Flush last chunk
        if current_parts:
            chunks.append(" ".join(current_parts))

        # Phase 3 Change 13B: cap at 15 chunks (was 20)
        if len(chunks) > 15:
            logger.info(f"Capping chunks: {len(chunks)} → 15")
            chunks = chunks[:15]

        return chunks

    # ── Phase 3 Change 13C: Faithfulness Scoring ─────────────────────────────

    def compute_faithfulness(self, summary: str, source_text: str) -> Dict:
        """
        Score whether the summary is entailed by (grounded in) the source text.

        Uses NLI: Natural Language Inference.
        NLI asks: "Given the PREMISE (source_text), does the HYPOTHESIS (summary)
        follow logically?" If YES → "entailment" → high faithfulness.

        We use the first 1000 chars of source_text as the premise because:
          - NLI models have a 512-token input limit
          - The abstract/intro contains the most factual claims
          - 1000 chars ≈ 200 tokens, leaving room for the summary hypothesis

        Returns:
          {
            "score": float 0.0–1.0 (entailment probability),
            "label": "High" | "Medium" | "Low — verify manually",
            "model":  "cross-encoder/nli-deberta-v3-small"
          }
        """
        try:
            nli_model = self._get_nli_model()
            premise = source_text[:1000]  # Keep within 512-token budget
            hypothesis = summary

            # CrossEncoder returns logits for [contradiction, entailment, neutral]
            # (order defined by model config id2label)
            raw_scores = nli_model.predict([(premise, hypothesis)])

            # Softmax over logits → probabilities
            import numpy as np
            exp_scores = np.exp(raw_scores[0] - np.max(raw_scores[0]))
            probs = exp_scores / exp_scores.sum()

            # nli-deberta-v3-small label order: {0: contradiction, 1: entailment, 2: neutral}
            entailment_prob = float(probs[1])
            label = _score_to_label(entailment_prob)

            logger.info(
                f"Faithfulness: score={entailment_prob:.3f} → label=\'{label}\'"
            )
            return {
                "score": round(entailment_prob, 4),
                "label": label,
                "model": "cross-encoder/nli-deberta-v3-small",
            }

        except Exception as e:
            logger.warning(f"Faithfulness scoring failed: {e}")
            return {
                "score": None,
                "label": "Unknown",
                "model": "cross-encoder/nli-deberta-v3-small",
            }

    # ── Core Summarization ────────────────────────────────────────────────────

    def _summarize_sync(self, text: str, max_length: int, min_length: int) -> dict:
        """
        Summarize text with automatic long-document handling.

        For short text (≤ 1024 tokens): single BART pass, num_beams=4.
        For long text (> 1024 tokens):
          1. Semantic chunk (≤ 900 tokens each, ≤ 15 chunks)
          2. Summarize each chunk in parallel (ThreadPoolExecutor)
             num_beams=4 in chunk pass — Phase 3 Change 13D
          3. Merge chunk summaries
          4. Re-summarize merged text if still too long
          5. Compute faithfulness against source text

        Returns dict with: summary, original_length, summary_length,
                           faithfulness (score + label), source_used
        """
        summarizer, tokenizer = self._get_pipeline()
        token_count = len(tokenizer.encode(text))
        source_for_faithfulness = text[:2000]  # Store for faithfulness check

        if token_count <= 1024:
            result = summarizer(
                text,
                max_length=max_length,
                min_length=min(min_length, max_length - 1),
                do_sample=False,
                num_beams=4,
                early_stopping=True,
                length_penalty=2.0,
            )
            summary_text = result[0]["summary_text"]

        else:
            logger.info(
                f"Long document ({token_count} tokens) — semantic chunked summarization"
            )
            # Phase 3 Change 13B: semantic chunking
            chunks = self._semantic_chunk(text, max_tokens=900)
            logger.info(f"Split into {len(chunks)} semantic chunks")

            chunk_max = max(60, max_length // max(len(chunks), 1))
            chunk_min = max(30, chunk_max // 3)

            # Parallel chunk summarization (CPU-bound → ThreadPoolExecutor)
            def _summarize_one_chunk(chunk: str) -> str:
                result = summarizer(
                    chunk,
                    max_length=chunk_max,
                    min_length=chunk_min,
                    do_sample=False,
                    num_beams=4,         # Phase 3 Change 13D: 2 → 4
                    early_stopping=True,
                    length_penalty=1.5,
                )
                return result[0]["summary_text"]

            chunk_summaries = []
            max_workers = min(4, len(chunks))
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {
                    executor.submit(_summarize_one_chunk, chunk): i
                    for i, chunk in enumerate(chunks)
                }
                # Collect in submission order (not completion order) for coherence
                ordered = sorted(futures.items(), key=lambda kv: kv[1])
                for future, i in ordered:
                    try:
                        chunk_summaries.append(future.result())
                        logger.info(f"  Chunk {i + 1}/{len(chunks)} summarized")
                    except Exception as e:
                        logger.error(f"Chunk {i + 1} failed: {e}")
                        chunk_summaries.append("")

            # Merge and re-summarize
            merged = " ".join(s for s in chunk_summaries if s)
            merged_tokens = len(tokenizer.encode(merged))

            if merged_tokens > 1024:
                # Truncate merged to 1024 tokens before final pass
                merged = tokenizer.decode(
                    tokenizer.encode(merged, truncation=True, max_length=1024),
                    skip_special_tokens=True,
                )

            final_result = summarizer(
                merged,
                max_length=max_length,
                min_length=min(min_length, max_length - 1),
                do_sample=False,
                num_beams=4,
                early_stopping=True,
                length_penalty=2.0,
            )
            summary_text = final_result[0]["summary_text"]

        # Phase 3 Change 13C: faithfulness check after every summarization
        faithfulness = self.compute_faithfulness(summary_text, source_for_faithfulness)

        return {
            "summary": summary_text,
            "original_length": len(text.split()),
            "summary_length": len(summary_text.split()),
            "faithfulness": faithfulness,
        }

    # ── PDF / HTML Text Fetching ──────────────────────────────────────────────

    def _fetch_pdf_text_sync(self, pdf_url: str) -> Optional[str]:
        """
        Attempt to extract text from arXiv\'s HTML paper version.
        Falls back gracefully if HTML is unavailable (returns None → caller
        falls back to abstract).

        arXiv provides HTML versions for most 2022+ papers at:
          https://arxiv.org/html/{arxiv_id}
        HTML text is much cleaner than PDF-extracted text for summarization.
        """
        try:
            import urllib.request

            arxiv_id = pdf_url.split("/pdf/")[-1].replace(".pdf", "").rstrip("/")
            html_url = f"https://arxiv.org/html/{arxiv_id}"

            req = urllib.request.Request(
                html_url,
                headers={"User-Agent": "Mozilla/5.0 ResearchPaperAI/2.0"},
            )
            with urllib.request.urlopen(req, timeout=15) as response:
                html = response.read().decode("utf-8", errors="ignore")

            # Strip HTML tags
            text = re.sub(r"<[^>]+>", " ", html)
            text = re.sub(r"\\s+", " ", text).strip()

            if len(text) > 500:
                logger.info(f"Fetched HTML paper text: {len(text.split())} words")
                return text

        except Exception as e:
            logger.warning(f"HTML fetch failed ({e}), will use abstract")

        return None

    # ── Public Async API ──────────────────────────────────────────────────────

    async def summarize(
        self,
        text: str,
        max_length: int = None,
        min_length: int = None,
    ) -> dict:
        """Async summarize — abstract or short text. Adds faithfulness score."""
        max_length = max_length or settings.max_summary_length
        min_length = min_length or settings.min_summary_length
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, lambda: self._summarize_sync(text, max_length, min_length)
        )

    async def summarize_full_paper(
        self,
        arxiv_id: str,
        pdf_url: str,
        abstract: str,
        max_words: int = 200,
    ) -> dict:
        """
        Summarize the full paper text (arXiv HTML version).
        Falls back to abstract if HTML is unavailable.
        The faithfulness score is computed against the source text used
        (full paper text or abstract — the \'source\' key in the result
        tells the frontend which was used).
        """
        loop = asyncio.get_event_loop()

        full_text = await loop.run_in_executor(
            None, lambda: self._fetch_pdf_text_sync(pdf_url)
        )

        source = "full_paper"
        if not full_text or len(full_text.split()) < 200:
            logger.info(f"Using abstract for {arxiv_id} (full text unavailable)")
            full_text = abstract
            source = "abstract"

        # Map max_words to BART token length (approx 1.3 tokens per word)
        max_length = min(int(max_words * 1.3), 600)
        min_length = max(int(max_words * 0.5), 50)

        result = await loop.run_in_executor(
            None,
            lambda: self._summarize_sync(full_text, max_length, min_length),
        )
        result["source"] = source
        result["arxiv_id"] = arxiv_id
        return result

    async def batch_summarize(self, texts: list) -> list:
        """Summarize a list of texts sequentially."""
        summaries = []
        for text in texts:
            summaries.append(await self.summarize(text))
        return summaries


# Module-level singleton
summarization_service = SummarizationService()