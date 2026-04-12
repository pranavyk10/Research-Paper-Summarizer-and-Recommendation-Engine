# backend/app/utils/gpu_utils.py
"""
GPU introspection and safe device selection utilities.

Centralizes all CUDA/device detection so every service imports from here
instead of calling torch.cuda.is_available() directly. This prevents
inconsistent device placement across the codebase and gives one place
to handle the RTX 3050 (4GB VRAM) constraints.

Usage:
    from app.utils.gpu_utils import get_best_device, can_fit_model, MODEL_SIZES

    device = get_best_device()
    if can_fit_model(MODEL_SIZES["flan-t5-large"]):
        model = model.to(device)
    else:
        model = model.to("cpu")
"""

from loguru import logger
from typing import Optional


# ─── Model VRAM Footprint Reference ──────────────────────────────────────────
# Approximate VRAM requirements in MB at fp32 (halve for fp16).
# Used by can_fit_model() to gate GPU placement decisions.
MODEL_SIZES: dict[str, int] = {
    "specter2":        200,    # allenai/specter2_base — fp32 on GPU
    "bart-large":     1600,    # facebook/bart-large-cnn — too big for 4GB alongside others
    "flan-t5-large":  3000,    # google/flan-t5-large fp16 on GPU ≈ 1500 MB actual
    "flan-t5-base":    500,    # google/flan-t5-base fp32 ≈ 250 MB actual
    "nli-deberta":      85,    # cross-encoder/nli-deberta-v3-small — CPU only
    "cross-encoder":   120,    # cross-encoder/ms-marco-MiniLM-L-2-v2 — CPU only
    "all-mpnet":       420,    # all-mpnet-base-v2 (replaced, kept for reference)
}

# Headroom to keep free for CUDA operations and OS overhead (MB)
_VRAM_HEADROOM_MB: int = 512


# ─── Core Functions ───────────────────────────────────────────────────────────

def get_best_device(min_vram_mb: int = 2048) -> str:
    """
    Return the best available compute device.

    Returns "cuda" only if:
      - CUDA is available (GPU driver + PyTorch CUDA build)
      - Total VRAM >= min_vram_mb (default 2GB)

    Otherwise returns "cpu".

    Args:
        min_vram_mb: Minimum required VRAM in MB to consider GPU usable.
                     Default 2048 (2GB) — too little VRAM is worse than CPU
                     because of constant OOM interruptions.
    """
    try:
        import torch
        if not torch.cuda.is_available():
            logger.debug("get_best_device: CUDA not available, using CPU.")
            return "cpu"

        total_mb = torch.cuda.get_device_properties(0).total_memory / 1024 / 1024
        if total_mb < min_vram_mb:
            logger.warning(
                f"get_best_device: GPU has {total_mb:.0f} MB VRAM "
                f"(minimum {min_vram_mb} MB required). Using CPU."
            )
            return "cpu"

        device_name = torch.cuda.get_device_name(0)
        logger.info(
            f"get_best_device: Using GPU '{device_name}' "
            f"with {total_mb:.0f} MB VRAM."
        )
        return "cuda"

    except ImportError:
        logger.warning("get_best_device: PyTorch not installed. Using CPU.")
        return "cpu"
    except Exception as e:
        logger.warning(f"get_best_device: Unexpected error ({e}). Using CPU.")
        return "cpu"


def get_total_vram_mb() -> int:
    """
    Return total VRAM of the primary GPU in MB.
    Returns 0 if CUDA is unavailable.
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return 0
        return int(torch.cuda.get_device_properties(0).total_memory / 1024 / 1024)
    except Exception:
        return 0


def get_free_vram_mb() -> int:
    """
    Return currently free (unreserved) VRAM in MB.

    Note: 'free' = total - reserved by PyTorch memory pool.
    This is the practical limit for placing a new model on GPU.
    Returns 0 if CUDA is unavailable.
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return 0
        total_mb    = torch.cuda.get_device_properties(0).total_memory / 1024 / 1024
        reserved_mb = torch.cuda.memory_reserved(0) / 1024 / 1024
        return int(total_mb - reserved_mb)
    except Exception:
        return 0


def get_allocated_vram_mb() -> int:
    """
    Return VRAM currently allocated by active tensors in MB.
    Useful for tracking memory growth across model loads.
    Returns 0 if CUDA is unavailable.
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return 0
        return int(torch.cuda.memory_allocated(0) / 1024 / 1024)
    except Exception:
        return 0


def can_fit_model(model_size_mb: int, headroom_mb: Optional[int] = None) -> bool:
    """
    Check whether a model of the given size can be loaded onto the GPU.

    Uses free VRAM (total - reserved) minus a headroom buffer.
    A model in fp16 uses roughly half its fp32 size — pass the fp16 size
    explicitly if loading with torch_dtype=torch.float16.

    Args:
        model_size_mb:  Estimated VRAM footprint of the model in MB.
        headroom_mb:    VRAM to keep free for CUDA ops. Defaults to 512 MB.

    Returns:
        True if the model fits with headroom, False otherwise.

    Example:
        # flan-t5-large in fp16 ≈ 1500 MB actual VRAM
        if can_fit_model(1500):
            model = model.to("cuda")
    """
    if headroom_mb is None:
        headroom_mb = _VRAM_HEADROOM_MB

    free_mb = get_free_vram_mb()
    if free_mb == 0:
        return False  # CUDA not available

    fits = free_mb >= (model_size_mb + headroom_mb)
    if not fits:
        logger.warning(
            f"can_fit_model: Model needs {model_size_mb} MB + "
            f"{headroom_mb} MB headroom = {model_size_mb + headroom_mb} MB, "
            f"but only {free_mb} MB free. Will use CPU."
        )
    return fits


def print_gpu_summary() -> None:
    """
    Print a human-readable GPU summary to the log.
    Called at startup to confirm hardware is detected correctly.

    Example output:
        GPU Summary:
          Device:     NVIDIA GeForce RTX 3050 Laptop GPU
          Total VRAM: 4096 MB
          Free VRAM:  4096 MB (nothing loaded yet)
          CUDA:       12.1
    """
    try:
        import torch
        if not torch.cuda.is_available():
            logger.info("GPU Summary: No CUDA GPU detected. Running on CPU only.")
            return

        props       = torch.cuda.get_device_properties(0)
        total_mb    = props.total_memory / 1024 / 1024
        free_mb     = get_free_vram_mb()
        cuda_ver    = torch.version.cuda or "unknown"

        logger.info(
            f"GPU Summary:\n"
            f"  Device:     {props.name}\n"
            f"  Total VRAM: {total_mb:.0f} MB\n"
            f"  Free VRAM:  {free_mb:.0f} MB\n"
            f"  CUDA:       {cuda_ver}\n"
            f"  PyTorch:    {torch.__version__}"
        )

        # Warn if VRAM is lower than expected for an RTX 3050
        if total_mb < 3500:
            logger.warning(
                f"GPU has only {total_mb:.0f} MB VRAM. "
                f"flan-t5-large in fp16 requires ~1500 MB. "
                f"If loading fails, set RAG_DEVICE=cpu in .env"
            )

    except Exception as e:
        logger.warning(f"print_gpu_summary failed: {e}")


def clear_gpu_cache() -> None:
    """
    Release unused cached memory back to the GPU memory pool.
    Call this after deleting a model or between large operations.
    Safe to call when CUDA is unavailable (does nothing).
    """
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.debug("GPU cache cleared.")
    except Exception as e:
        logger.debug(f"clear_gpu_cache: {e}")