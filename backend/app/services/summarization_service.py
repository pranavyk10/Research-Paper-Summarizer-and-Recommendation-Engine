import asyncio
import re
from typing import Optional
from loguru import logger
from app.config import settings


class SummarizationService:
    def __init__(self):
        self._tokenizer = None
        self._model = None
        self._pipeline = None

    def _get_pipeline(self):
        if self._pipeline is None:
            import torch
            from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
            logger.info(f"Loading summarization model: {settings.summarization_model}")
            device = 0 if torch.cuda.is_available() else -1
            self._tokenizer = AutoTokenizer.from_pretrained(settings.summarization_model)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(settings.summarization_model)
            self._pipeline = pipeline(
                "summarization",
                model=self._model,
                tokenizer=self._tokenizer,
                device=device,
            )
            logger.info("Summarization model loaded")
        return self._pipeline, self._tokenizer

    def _chunk_text(self, text: str, max_tokens: int = 900) -> list:
        """Split text into overlapping chunks that fit within model token limit."""
        summarizer, tokenizer = self._get_pipeline()
        words = text.split()
        chunks = []
        chunk_words = []
        token_count = 0

        for word in words:
            word_tokens = len(tokenizer.encode(word, add_special_tokens=False))
            if token_count + word_tokens > max_tokens and chunk_words:
                chunks.append(" ".join(chunk_words))
                # 10% overlap between chunks for context continuity
                overlap = chunk_words[-max(1, len(chunk_words) // 10):]
                chunk_words = overlap
                token_count = sum(
                    len(tokenizer.encode(w, add_special_tokens=False))
                    for w in chunk_words
                )
            chunk_words.append(word)
            token_count += word_tokens

        if chunk_words:
            chunks.append(" ".join(chunk_words))

        return chunks

    def _summarize_sync(
        self, text: str, max_length: int, min_length: int
    ) -> dict:
        """
        Summarize text. Handles long documents via chunking + merge.
        For documents > 1024 tokens: chunk → summarize each → merge → re-summarize.
        """
        summarizer, tokenizer = self._get_pipeline()
        token_count = len(tokenizer.encode(text))

        if token_count <= 1024:
            # Short text — direct summarization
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
            # Long document — chunk, summarize each, merge summaries
            logger.info(f"Long document ({token_count} tokens) — using chunked summarization")
            chunks = self._chunk_text(text, max_tokens=900)
            logger.info(f"Split into {len(chunks)} chunks")

            chunk_summaries = []
            chunk_max = max(60, max_length // max(len(chunks), 1))
            chunk_min = max(30, chunk_max // 3)

            for i, chunk in enumerate(chunks):
                chunk_result = summarizer(
                    chunk,
                    max_length=chunk_max,
                    min_length=chunk_min,
                    do_sample=False,
                    num_beams=2,
                    early_stopping=True,
                )
                chunk_summaries.append(chunk_result[0]["summary_text"])
                logger.info(f"  Chunk {i+1}/{len(chunks)} summarized")

            # Merge chunk summaries and re-summarize for coherence
            merged = " ".join(chunk_summaries)
            merged_tokens = len(tokenizer.encode(merged))

            if merged_tokens > 1024:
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

        return {
            "summary": summary_text,
            "original_length": len(text.split()),
            "summary_length": len(summary_text.split()),
        }

    def _fetch_pdf_text_sync(self, pdf_url: str) -> Optional[str]:
        """
        Attempt to extract text from arXiv PDF.
        Falls back to abstract if PDF parsing fails.
        """
        try:
            import urllib.request
            import io

            # Use arxiv HTML abstract page text extraction (no heavy PDF lib needed)
            # arXiv provides HTML versions for most papers
            arxiv_id = pdf_url.split("/pdf/")[-1].replace(".pdf", "").rstrip("/")
            html_url = f"https://arxiv.org/html/{arxiv_id}"

            req = urllib.request.Request(
                html_url,
                headers={"User-Agent": "Mozilla/5.0 ResearchPaperAI/2.0"}
            )
            with urllib.request.urlopen(req, timeout=15) as response:
                html = response.read().decode("utf-8", errors="ignore")

            # Extract text from HTML — strip tags
            text = re.sub(r"<[^>]+>", " ", html)
            text = re.sub(r"\s+", " ", text).strip()

            # Remove boilerplate header/footer noise
            if len(text) > 500:
                logger.info(f"Fetched HTML paper text: {len(text.split())} words")
                return text

        except Exception as e:
            logger.warning(f"HTML fetch failed ({e}), will use abstract")

        return None

    async def summarize(
        self,
        text: str,
        max_length: int = None,
        min_length: int = None,
    ) -> dict:
        """Async summarize — abstract or short text."""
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
        Summarize the full paper text (HTML version from arXiv).
        Falls back to abstract if HTML is unavailable.
        max_words: user-controlled target length (100–500 words).
        """
        loop = asyncio.get_event_loop()

        # Try fetching full paper HTML text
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
        summaries = []
        for text in texts:
            summaries.append(await self.summarize(text))
        return summaries


summarization_service = SummarizationService()
