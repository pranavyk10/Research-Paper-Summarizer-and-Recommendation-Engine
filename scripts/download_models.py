#!/usr/bin/env python3
"""
STEP 2 — Pre-download all ML models so first API request is instant.
Usage: python scripts/download_models.py
Models: all-MiniLM-L6-v2 | facebook/bart-large-cnn | google/flan-t5-base
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))


def download_embedding_model():
    print("\n[1/3] Downloading embedding model: all-MiniLM-L6-v2 (~90MB)...")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    # Quick test
    vec = model.encode("test sentence")
    print(f"      ✅ Loaded — output dim: {vec.shape[0]}")


def download_summarization_model():
    print("\n[2/3] Downloading summarization model: facebook/bart-large-cnn (~1.6GB)...")
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    AutoTokenizer.from_pretrained("facebook/bart-large-cnn")
    AutoModelForSeq2SeqLM.from_pretrained("facebook/bart-large-cnn")
    print("      ✅ Loaded")


def download_rag_model():
    print("\n[3/3] Downloading RAG LLM: google/flan-t5-base (~990MB)...")
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    AutoTokenizer.from_pretrained("google/flan-t5-base")
    AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
    print("      ✅ Loaded")


if __name__ == "__main__":
    print("=" * 55)
    print("  Research Paper AI — Model Downloader")
    print("  Total download: ~2.7GB (cached after first run)")
    print("=" * 55)

    download_embedding_model()
    download_summarization_model()
    download_rag_model()

    print("\n✅ All models downloaded and cached!")
    print("   You can now start the server without cold-start delays.")
