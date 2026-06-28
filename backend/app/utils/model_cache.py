import os
from pathlib import Path

_configured = False


def configure_model_cache() -> Path:
    """Pin HuggingFace / sentence-transformers cache inside the project."""
    global _configured
    backend_root = Path(__file__).resolve().parents[2]
    cache_root = backend_root / "data" / "models_cache"
    cache_root.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("HF_HOME", str(cache_root))
    os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(cache_root))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    _configured = True
    return cache_root


def get_models_cache_dir() -> str:
    return str(configure_model_cache())
