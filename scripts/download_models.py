"""
STEP 2 — Pre-download all ML models so the first API request is instant.

Phase 3 Change 19: Updated model list:
  REMOVED : all-MiniLM-L6-v2  (replaced by SPECTER2)
  REMOVED : google/flan-t5-base (replaced by flan-t5-large)
  KEPT    : facebook/bart-large-cnn (~1.6 GB)
  ADDED   : allenai/specter2_base  (~200 MB)
  ADDED   : google/flan-t5-large   (~3.0 GB)
  ADDED   : cross-encoder/nli-deberta-v3-small (~85 MB)

Total first-run download: ~4.9 GB
Cached forever at: ~/.cache/huggingface/hub/

Usage:
    python scripts/download_models.py
"""

import sys
import os
import shutil
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))


# ── Pre-flight checks ─────────────────────────────────────────────────────────

def _check_disk_space(min_gb: float = 6.0) -> bool:
    """Warn if less than min_gb GB free on the HuggingFace cache drive."""
    try:
        cache_dir = os.path.expanduser("~/.cache/huggingface")
        os.makedirs(cache_dir, exist_ok=True)
        total, used, free = shutil.disk_usage(cache_dir)
        free_gb = free / (1024 ** 3)
        if free_gb < min_gb:
            print(f"\\n⚠  LOW DISK SPACE: {free_gb:.1f} GB free on cache drive.")
            print(f"   This download needs ~{min_gb:.0f} GB free.")
            answer = input("   Continue anyway? [y/N]: ").strip().lower()
            return answer == "y"
        print(f"   Disk space OK: {free_gb:.1f} GB free")
        return True
    except Exception as e:
        print(f"   Disk check skipped: {e}")
        return True


def _check_gpu_vram() -> None:
    """Print a VRAM warning if the GPU has less than 3 GB free."""
    try:
        import torch
        if not torch.cuda.is_available():
            print("   GPU: Not available — all models will use CPU (slower but functional)")
            return
        props = torch.cuda.get_device_properties(0)
        total_vram_gb = props.total_memory / (1024 ** 3)
        print(f"   GPU: {props.name}  |  VRAM: {total_vram_gb:.1f} GB total")
        if total_vram_gb < 3.0:
            print(
                f"   ⚠  flan-t5-large requires ~1.5 GB VRAM in fp16. "
                f"Your GPU has {total_vram_gb:.1f} GB — it will fall back to CPU "
                f"(slower but fully functional)."
            )
        else:
            print("   flan-t5-large will load on GPU in fp16 ✅")
    except ImportError:
        print("   GPU check skipped (torch not installed yet)")


# ── Individual model downloaders ──────────────────────────────────────────────

def download_specter2():
    """
    allenai/specter2_base — ~200 MB
    Scientific paper embedding model, purpose-built on Semantic Scholar citation graphs.
    Replaces all-mpnet-base-v2 and all-MiniLM-L6-v2 for paper retrieval.
    """
    print("\\n[1/4] Downloading embedding model: allenai/specter2_base (~200 MB)...")
    from sentence_transformers import SentenceTransformer
    # specter2_base is a standard SentenceTransformer model — no adapter needed for base variant
    model = SentenceTransformer("allenai/specter2_base")
    test_text = "Attention is all you need: transformer architecture for NLP tasks"
    vec = model.encode(test_text)
    assert vec.shape[0] == 768, f"Expected 768-dim, got {vec.shape[0]}"
    print(f"      ✅ Loaded — output dim: {vec.shape[0]} (confirms 768-dim, FAISS compatible)")
    del model


def download_bart_large_cnn():
    """
    facebook/bart-large-cnn — ~1.6 GB
    Scientific-capable summarization model. This was already downloaded by the old
    script but never used due to the config bug fixed in Phase 1 Change 1.
    """
    print("\\n[2/4] Downloading summarization model: facebook/bart-large-cnn (~1.6 GB)...")
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    tokenizer = AutoTokenizer.from_pretrained("facebook/bart-large-cnn")
    model = AutoModelForSeq2SeqLM.from_pretrained("facebook/bart-large-cnn")
    # Quick encode test
    test_ids = tokenizer.encode("Test sentence for validation.", return_tensors="pt")
    assert test_ids.shape[1] > 0
    print(f"      ✅ Loaded — vocab size: {tokenizer.vocab_size:,}")
    del model, tokenizer


def download_flan_t5_large():
    """
    google/flan-t5-large — ~3.0 GB (fp32 download, loaded fp16 at runtime)
    780M parameter instruction-following model.
    Replaces flan-t5-base (250M). Much better at extracting precise facts from
    scientific text for the RAG Q&A endpoint.
    At runtime loads with torch_dtype=float16 → ~1.5 GB VRAM.
    """
    print("\\n[3/4] Downloading RAG LLM: google/flan-t5-large (~3.0 GB)...")
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-large")
    # Download in fp32 (HuggingFace standard) — converted to fp16 at load time
    model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-large")
    param_count = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"      ✅ Loaded — {param_count:.0f}M parameters")
    del model, tokenizer


def download_nli_deberta():
    """
    cross-encoder/nli-deberta-v3-small — ~85 MB
    NLI (Natural Language Inference) cross-encoder used for faithfulness scoring.
    After summarization, we score: does the source text ENTAIL the summary?
    Low entailment score = likely hallucination → flagged as "Low" faithfulness.
    Runs on CPU, ~0.3s per call.
    """
    print("\\n[4/4] Downloading NLI faithfulness model: cross-encoder/nli-deberta-v3-small (~85 MB)...")
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tokenizer = AutoTokenizer.from_pretrained("cross-encoder/nli-deberta-v3-small")
    model = AutoModelForSequenceClassification.from_pretrained("cross-encoder/nli-deberta-v3-small")
    print(f"      ✅ Loaded — labels: {list(model.config.id2label.values())}")
    del model, tokenizer


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  Research Paper AI — Phase 3 Model Downloader")
    print("=" * 60)
    print("  Model manifest:")
    print("    [1] allenai/specter2_base          ~200 MB  (embeddings)")
    print("    [2] facebook/bart-large-cnn       ~1.6 GB  (summarization)")
    print("    [3] google/flan-t5-large           ~3.0 GB  (RAG Q&A)")
    print("    [4] cross-encoder/nli-deberta-v3-small ~85 MB (faithfulness)")
    print("  ─────────────────────────────────────────────────────")
    print("  Total first-run download : ~4.9 GB")
    print("  Cached after first run   : ~/.cache/huggingface/hub/")
    print("=" * 60)

    print("\\n  Running pre-flight checks...")
    if not _check_disk_space(min_gb=6.0):
        print("  Aborted by user.")
        sys.exit(0)
    _check_gpu_vram()

    print("\\n  Starting downloads...")
    try:
        download_specter2()
        download_bart_large_cnn()
        download_flan_t5_large()
        download_nli_deberta()
    except KeyboardInterrupt:
        print("\\n\\n  ⚠  Download interrupted. Re-run to resume (HuggingFace resumes automatically).")
        sys.exit(1)
    except Exception as e:
        print(f"\\n\\n  ❌ Download failed: {e}")
        print("  Fix the error above and re-run — already-downloaded models won\'t re-download.")
        sys.exit(1)

    print("\\n" + "=" * 60)
    print("  ✅ All models downloaded and cached!")
    print("  Next steps:")
    print("    python scripts/setup_database.py   (if not done yet)")
    print("    python scripts/populate_data.py")
    print("    python scripts/build_index.py")
    print("=" * 60)


