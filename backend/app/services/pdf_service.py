# backend/app/services/pdf_service.py
# ─────────────────────────────────────────────────────────────────────────────
# PDF Parsing Service — Phase 1
#
# Responsibilities:
#   1. Extract raw text from a PDF file path using PyMuPDF (fitz)
#   2. Clean extracted text (reuses helpers.clean_text — strips LaTeX, HTML,
#      normalises whitespace) so it's ready for Groq without extra preprocessing
#   3. Chunk full text into overlapping windows for RAG context retrieval
#   4. Detect scanned/image-only PDFs and return a structured fallback so
#      callers never receive an empty string silently
#
# Design decisions:
#   - Chunking is WORD-based, not token-based.
#     ~800 words ≈ ~1,100 tokens for most academic English (GPT-family BPE).
#     This fits comfortably inside Groq's context window while keeping each
#     chunk semantically dense enough for TF-IDF similarity in Phase 3.
#   - 100-word overlap prevents context loss at chunk boundaries (e.g. a
#     sentence that starts at word 799 and ends at word 820 still appears in
#     full in the next chunk).
#   - Page-by-page extraction: fitz iterates pages so we can log per-page
#     word counts and detect image-only pages early.
#   - Async public API via run_in_executor: fitz is CPU-bound + blocking I/O.
#     Wrapping in executor keeps the FastAPI event loop free (same pattern as
#     summarization_service._summarize_sync and rag_service._generate_sync).
#   - Singleton at module bottom: mirrors all other services in this project.
#
# Scanned PDF detection logic:
#   A PDF is considered "scanned / image-only" when the total extracted word
#   count across ALL pages is < MIN_WORDS_FOR_TEXT (50). This threshold is
#   conservative — a real text PDF always has at least a title + abstract
#   which gives 100–200 words. If < 50 words are extracted, fitz found no
#   selectable text layer, meaning the pages are raster images (scans).
#   In that case we return is_scanned=True and a human-readable fallback
#   message instead of an empty string — callers can surface this to the user.
# ─────────────────────────────────────────────────────────────────────────────

import asyncio
import os
from dataclasses import dataclass, field
from typing import List, Optional

from loguru import logger

from app.config import settings
from app.utils.helpers import clean_text

# ── Constants ────────────────────────────────────────────────────────────────

# A real text-layer PDF always yields at least a title + abstract (~100 words).
# Below 50 means fitz found almost nothing — treat as scanned.
MIN_WORDS_FOR_TEXT: int = 50

# Hard cap on characters fed to the chunker.
# PyMuPDF can return very long strings from 100-page papers; we don't need
# more than ~120,000 chars (≈ 20,000 words) for any downstream task.
MAX_CHARS_EXTRACTED: int = 120_000

SCANNED_FALLBACK_MSG: str = (
    "This PDF appears to be a scanned document or image-only file. "
    "No selectable text layer was found. "
    "Please use a PDF with an embedded text layer (most arXiv papers qualify)."
)


# ── Data classes — typed return objects ──────────────────────────────────────

@dataclass
class PDFChunk:
    """A single overlapping text chunk suitable for RAG retrieval."""
    index: int          # 0-based chunk position within the document
    text: str           # cleaned chunk text
    word_count: int     # number of words in this chunk
    char_start: int     # character offset in full_text where chunk begins
    char_end: int       # character offset in full_text where chunk ends


@dataclass
class PDFParseResult:
    """
    Full result returned by PDFService.parse().

    Fields consumed by summarization_service  → full_text, word_count, is_scanned
    Fields consumed by rag_service            → chunks, chunk_count, is_scanned
    Fields used for logging / API response    → filename, page_count, is_scanned,
                                                 fallback_message
    """
    filename: str
    full_text: str                           # cleaned concatenated text of all pages
    word_count: int                          # word count of full_text
    page_count: int                          # total pages in the PDF
    pages_with_text: int                     # pages that yielded >0 words
    chunks: List[PDFChunk] = field(default_factory=list)
    chunk_count: int = 0
    is_scanned: bool = False                 # True → no text layer found
    fallback_message: Optional[str] = None  # set when is_scanned=True


# ── Service class ─────────────────────────────────────────────────────────────

class PDFService:
    """
    Stateless service — no model to load, no persistent state.
    All public methods are async (run_in_executor for blocking fitz calls).
    """

    def __init__(self):
        # chunk_size and overlap are read from settings so they can be tuned
        # via .env without code changes (Phase 7 adds these to config.py).
        # Fallback defaults match the plan: 800 words / 100 overlap.
        self.chunk_size: int = getattr(settings, "rag_chunk_size", 800)
        self.chunk_overlap: int = getattr(settings, "rag_chunk_overlap", 100)
        logger.info(
            f"PDFService initialised | "
            f"chunk_size={self.chunk_size} words | "
            f"overlap={self.chunk_overlap} words"
        )

    # ── Private: text extraction ──────────────────────────────────────────────

    def _extract_text_sync(self, file_path: str) -> dict:
        """
        Synchronous PyMuPDF text extraction.
        Returns a raw dict so the async wrapper can process it without
        importing fitz outside the executor thread.

        Returns:
            {
                "pages": List[str],   # raw text per page (before cleaning)
                "page_count": int,
            }
        """
        try:
            import fitz  # PyMuPDF — imported lazily to avoid import-time crash
        except ImportError:
            raise RuntimeError(
                "PyMuPDF is not installed. "
                "Add 'pymupdf==1.24.3' to requirements.txt and reinstall."
            )

        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"PDF not found at path: {file_path}")

        logger.info(f"Opening PDF: {file_path}")

        doc = fitz.open(file_path)
        page_count = len(doc)
        pages: List[str] = []

        for page_num in range(page_count):
            page = doc[page_num]
            # get_text("text") returns plain UTF-8 text preserving line breaks.
            # "blocks" mode gives better structure for multi-column layouts but
            # produces list output — "text" is simpler and sufficient here.
            raw = page.get_text("text")
            pages.append(raw)
            word_count = len(raw.split())
            if word_count > 0:
                logger.debug(
                    f"  Page {page_num + 1}/{page_count}: {word_count} words extracted"
                )
            else:
                logger.debug(
                    f"  Page {page_num + 1}/{page_count}: no text (image/blank)"
                )

        doc.close()
        logger.info(
            f"Extraction complete | {page_count} pages read from "
            f"{os.path.basename(file_path)}"
        )
        return {"pages": pages, "page_count": page_count}

    # ── Private: cleaning ─────────────────────────────────────────────────────

    def _clean_pages(self, pages: List[str]) -> tuple:
        """
        Join page texts, apply clean_text() from helpers (strips LaTeX, HTML,
        normalises whitespace), and enforce MAX_CHARS_EXTRACTED cap.

        Returns:
            (cleaned_full_text: str, pages_with_text_count: int)
        """
        pages_with_text = sum(1 for p in pages if len(p.split()) > 0)
        raw_combined = "\n\n".join(pages)

        # Reuse the existing clean_text utility — it already handles:
        # LaTeX commands, math environments, HTML tags, URL removal,
        # and whitespace normalisation. Keeps pdf_service free of duplication.
        cleaned = clean_text(raw_combined)

        # Cap at MAX_CHARS_EXTRACTED to avoid passing 500-page books to Groq
        if len(cleaned) > MAX_CHARS_EXTRACTED:
            logger.warning(
                f"PDF text truncated from {len(cleaned):,} to "
                f"{MAX_CHARS_EXTRACTED:,} chars (cap)"
            )
            cleaned = cleaned[:MAX_CHARS_EXTRACTED]

        return cleaned, pages_with_text

    # ── Private: chunking ─────────────────────────────────────────────────────

    def _build_chunks(self, full_text: str) -> List[PDFChunk]:
        """
        Split full_text into overlapping word-based windows.

        Algorithm:
            words = full_text.split()
            step  = chunk_size - chunk_overlap   (stride between windows)
            For each window start i (stepping by `step`):
                chunk_words = words[i : i + chunk_size]
                chunk_text  = " ".join(chunk_words)

        Why word-based over character-based:
            Word boundaries are more semantically stable. A character split
            at position 4000 can bisect a word; a word split at index 800
            always ends on a complete token. This improves TF-IDF scoring in
            Phase 3 because partial words skew term frequencies.

        char_start / char_end are approximate — they locate the chunk in the
        original full_text string for debugging and UI highlighting purposes.
        """
        if not full_text.strip():
            return []

        words = full_text.split()
        total_words = len(words)

        if total_words == 0:
            return []

        step = max(1, self.chunk_size - self.chunk_overlap)
        chunks: List[PDFChunk] = []
        char_cursor = 0  # tracks approximate position in full_text

        for chunk_index, i in enumerate(range(0, total_words, step)):
            chunk_words = words[i: i + self.chunk_size]
            if not chunk_words:
                break

            chunk_text = " ".join(chunk_words)
            word_count = len(chunk_words)

            # Approximate char offsets — used for logging/debugging only
            char_start = full_text.find(chunk_words[0], char_cursor)
            if char_start == -1:
                char_start = char_cursor  # fallback if word not found
            char_end = char_start + len(chunk_text)

            chunks.append(PDFChunk(
                index=chunk_index,
                text=chunk_text,
                word_count=word_count,
                char_start=char_start,
                char_end=char_end,
            ))

            # Advance cursor to avoid re-scanning from position 0 each time
            char_cursor = char_start + max(0, (step - 50) * 6)  # ~6 chars/word avg

            # Last chunk: if it covers all remaining words, we're done
            if i + self.chunk_size >= total_words:
                break

        logger.info(
            f"Chunking complete | {len(chunks)} chunks | "
            f"chunk_size={self.chunk_size} words | "
            f"overlap={self.chunk_overlap} words | "
            f"total_words={total_words}"
        )
        return chunks

    # ── Private: scanned PDF detection ───────────────────────────────────────

    def _is_scanned(self, full_text: str) -> bool:
        """
        Return True if the extracted text is too short to be a real text PDF.
        Threshold: MIN_WORDS_FOR_TEXT (50 words).
        """
        return len(full_text.split()) < MIN_WORDS_FOR_TEXT

    # ── Private: full parse pipeline (sync, runs in executor) ────────────────

    def _parse_sync(self, file_path: str) -> PDFParseResult:
        """
        Full synchronous parse pipeline:
            extract → clean → detect scanned → chunk

        Called by parse() via run_in_executor.
        """
        filename = os.path.basename(file_path)

        # Step 1: extract raw text per page
        extraction = self._extract_text_sync(file_path)
        pages: List[str] = extraction["pages"]
        page_count: int = extraction["page_count"]

        # Step 2: clean and join pages
        full_text, pages_with_text = self._clean_pages(pages)
        word_count = len(full_text.split())

        logger.info(
            f"PDF '{filename}' | {page_count} pages | "
            f"{pages_with_text} with text | {word_count:,} words after cleaning"
        )

        # Step 3: scanned PDF detection
        if self._is_scanned(full_text):
            logger.warning(
                f"PDF '{filename}' appears to be scanned/image-only "
                f"({word_count} words < threshold {MIN_WORDS_FOR_TEXT})"
            )
            return PDFParseResult(
                filename=filename,
                full_text="",
                word_count=0,
                page_count=page_count,
                pages_with_text=pages_with_text,
                chunks=[],
                chunk_count=0,
                is_scanned=True,
                fallback_message=SCANNED_FALLBACK_MSG,
            )

        # Step 4: build overlapping chunks
        chunks = self._build_chunks(full_text)

        return PDFParseResult(
            filename=filename,
            full_text=full_text,
            word_count=word_count,
            page_count=page_count,
            pages_with_text=pages_with_text,
            chunks=chunks,
            chunk_count=len(chunks),
            is_scanned=False,
            fallback_message=None,
        )

    # ── Public async API ──────────────────────────────────────────────────────

    async def parse(self, file_path: str) -> PDFParseResult:
        """
        Parse a PDF file and return a PDFParseResult.

        Runs the blocking fitz extraction in a thread executor so the
        FastAPI event loop is never blocked.

        Args:
            file_path: Absolute or relative path to the PDF on disk.
                       The file must already exist (caller saves the upload first).

        Returns:
            PDFParseResult with full_text, chunks, and metadata.
            If the PDF is scanned, result.is_scanned == True and
            result.fallback_message explains why to the user.

        Raises:
            FileNotFoundError: If file_path does not exist.
            RuntimeError:      If PyMuPDF is not installed.
        """
        loop = asyncio.get_event_loop()
        logger.info(f"PDFService.parse() called | file={os.path.basename(file_path)}")

        result: PDFParseResult = await loop.run_in_executor(
            None, lambda: self._parse_sync(file_path)
        )

        logger.info(
            f"PDFService.parse() done | "
            f"file={result.filename} | "
            f"pages={result.page_count} | "
            f"words={result.word_count:,} | "
            f"chunks={result.chunk_count} | "
            f"is_scanned={result.is_scanned}"
        )
        return result

    async def get_full_text(self, file_path: str) -> str:
        """
        Convenience method for summarization_service.
        Returns just the cleaned full text string.
        Returns the fallback message string if the PDF is scanned —
        the caller (summarize route) will surface this to the user.
        """
        result = await self.parse(file_path)
        if result.is_scanned:
            return result.fallback_message
        return result.full_text

    async def get_chunks(self, file_path: str) -> List[PDFChunk]:
        """
        Convenience method for rag_service.
        Returns just the chunks list.
        Returns empty list if PDF is scanned — caller must check this
        and return a user-friendly error instead of calling Groq with no context.
        """
        result = await self.parse(file_path)
        if result.is_scanned:
            logger.warning(
                f"get_chunks called on scanned PDF "
                f"'{os.path.basename(file_path)}' — returning empty list"
            )
            return []
        return result.chunks


# ── Module-level singleton ────────────────────────────────────────────────────
# Mirrors embedding_service, rag_service, summarization_service pattern.
# Stateless — safe to instantiate at import time (no model loading here).
pdf_service = PDFService()