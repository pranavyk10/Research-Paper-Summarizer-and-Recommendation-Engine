# backend/app/utils/helpers.py
import re
from typing import Any
from bson import ObjectId
from loguru import logger


# ─── MongoDB Document Cleaning ────────────────────────────────────────────────

def clean_mongo_doc(doc: dict) -> dict:
    """
    Recursively convert ObjectId fields to strings for JSON serialization.
    FIXED: original only handled top-level keys; now handles nested dicts too.
    """
    if doc is None:
        return {}
    cleaned = {}
    for key, value in doc.items():
        if isinstance(value, ObjectId):
            cleaned[key] = str(value)
        elif isinstance(value, dict):
            # FIXED: recurse into nested dicts
            cleaned[key] = clean_mongo_doc(value)
        elif isinstance(value, list):
            cleaned[key] = [
                clean_mongo_doc(i) if isinstance(i, dict) else
                str(i) if isinstance(i, ObjectId) else i
                for i in value
            ]
        else:
            cleaned[key] = value
    return cleaned


# ─── arXiv ID Utilities ───────────────────────────────────────────────────────

def strip_arxiv_version(arxiv_id: str) -> str:
    """Remove version suffix from arXiv ID (e.g. 2301.12345v3 → 2301.12345)."""
    return re.sub(r'v\d+$', '', arxiv_id.strip())


# ─── Text Utilities ───────────────────────────────────────────────────────────

def truncate_text(text: str, max_words: int = 500) -> str:
    """Truncate text to max_words words."""
    words = text.split()
    if len(words) <= max_words:
        return text
    return ' '.join(words[:max_words]) + '...'


def clean_text(text: str) -> str:
    """
    Clean raw text from arXiv HTML or PDF extraction for BART/flan-t5 input.

    Performs in order:
    1. Strip HTML tags       — arxiv HTML fetcher returns raw HTML with tags
    2. Remove LaTeX commands — \cite{}, \ref{}, \label{} break BART tokenizer
    3. Remove LaTeX math     — $...$ and $$...$$ are noise for abstractive models
    4. Normalize whitespace  — collapse multiple spaces/newlines to single space
    5. Strip leading/trailing whitespace

    Returns clean plain-text suitable for model input.
    """
    if not text:
        return ""

    # 1. Strip HTML tags (e.g. <p>, <span class="...">...</span>)
    text = re.sub(r'<[^>]+>', ' ', text)

    # 2. Remove common LaTeX citation/reference commands
    #    Covers: \cite{...}, \citep{...}, \citet{...}, \ref{...}, \label{...},
    #            \eqref{...}, \autoref{...}, \footnote{...}
    text = re.sub(
        r'\\(?:cite[pt]?|ref|label|eqref|autoref|footnote|footnotetext)\{[^}]*\}',
        ' ',
        text
    )

    # 3. Remove LaTeX math environments (common in arxiv papers)
    #    Inline: $...$ and \(...\)
    #    Display: $$...$$ and \[...\] and \begin{equation}...\end{equation}
    text = re.sub(r'\$\$.*?\$\$', ' [EQUATION] ', text, flags=re.DOTALL)
    text = re.sub(r'\\\[.*?\\\]', ' [EQUATION] ', text, flags=re.DOTALL)
    text = re.sub(
        r'\\begin\{(?:equation|align|gather|math)[*]?\}.*?\\end\{(?:equation|align|gather|math)[*]?\}',
        ' [EQUATION] ',
        text,
        flags=re.DOTALL
    )
    text = re.sub(r'\$[^$]+?\$', ' ', text)
    text = re.sub(r'\\\(.*?\\\)', ' ', text, flags=re.DOTALL)

    # 4. Remove other LaTeX commands (anything \command or \command{...})
    text = re.sub(r'\\[a-zA-Z]+\{[^}]*\}', ' ', text)
    text = re.sub(r'\\[a-zA-Z]+', ' ', text)

    # 5. Remove URLs (http/https)
    text = re.sub(r'https?://\S+', ' ', text)

    # 6. Normalize whitespace: collapse tabs, multiple spaces, multiple newlines
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)   # max 2 consecutive newlines
    text = text.strip()

    return text


# ─── GPU Memory Logging ───────────────────────────────────────────────────────

def log_gpu_memory(label: str = "") -> None:
    """
    Log current GPU VRAM usage via loguru.
    Safe to call even when CUDA is unavailable (logs a warning instead).

    Usage:
        log_gpu_memory("after loading SPECTER2")
        # → INFO | GPU VRAM [after loading SPECTER2]: 214 MB allocated / 4096 MB total
    """
    try:
        import torch
        if not torch.cuda.is_available():
            logger.debug("log_gpu_memory called but CUDA is not available.")
            return

        allocated_mb = torch.cuda.memory_allocated(0) / 1024 / 1024
        reserved_mb  = torch.cuda.memory_reserved(0)  / 1024 / 1024
        total_mb      = torch.cuda.get_device_properties(0).total_memory / 1024 / 1024
        free_mb       = total_mb - reserved_mb

        tag = f" [{label}]" if label else ""
        logger.info(
            f"GPU VRAM{tag}: "
            f"{allocated_mb:.0f} MB allocated | "
            f"{reserved_mb:.0f} MB reserved | "
            f"{free_mb:.0f} MB free | "
            f"{total_mb:.0f} MB total"
        )
    except Exception as e:
        logger.warning(f"log_gpu_memory failed: {e}")