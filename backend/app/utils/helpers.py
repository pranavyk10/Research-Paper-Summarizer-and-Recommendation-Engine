import re
from typing import Any
from bson import ObjectId


def clean_mongo_doc(doc: dict) -> dict:
    """Convert ObjectId fields to string for JSON serialization."""
    if doc is None:
        return {}
    cleaned = {}
    for key, value in doc.items():
        if isinstance(value, ObjectId):
            cleaned[key] = str(value)
        elif isinstance(value, dict):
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


def strip_arxiv_version(arxiv_id: str) -> str:
    """Remove version suffix from arXiv ID (e.g. 2301.12345v3 -> 2301.12345)."""
    return re.sub(r'v\d+$', '', arxiv_id.strip())


def truncate_text(text: str, max_words: int = 500) -> str:
    """Truncate text to max_words words."""
    words = text.split()
    if len(words) <= max_words:
        return text
    return ' '.join(words[:max_words]) + '...'
