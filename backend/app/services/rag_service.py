import asyncio
import torch
from loguru import logger
from app.config import settings


def _get_free_vram_mb() -> int:
    """Return free VRAM in MB on the primary GPU. Returns 0 if no GPU."""
    try:
        if not torch.cuda.is_available():
            return 0
        total = torch.cuda.get_device_properties(0).total_memory
        reserved = torch.cuda.memory_reserved(0)
        free = total - reserved
        return int(free / 1024 / 1024)
    except Exception:
        return 0


def _resolve_rag_device() -> str:
    """
    Determine the optimal device for flan-t5-large.

    Logic:
      1. If no GPU → CPU
      2. If GPU has < 3500 MB free VRAM → CPU (with quantization fallback)
         (flan-t5-large in fp16 needs ~1.5 GB, but we keep headroom for
          CUDA context + KV cache during generation)
      3. Otherwise → CUDA

    Called once at load time, not at import time (GPU state depends on
    what else is loaded).
    """
    if not torch.cuda.is_available():
        logger.info("RAG device: cpu (no GPU available)")
        return "cpu"

    free_mb = _get_free_vram_mb()
    if free_mb < 3500:
        logger.warning(
            f"RAG device: cpu (only {free_mb} MB VRAM free, need ≥3500 MB). "
            f"Will use CPU + int8 quantization."
        )
        return "cpu"

    logger.info(f"RAG device: cuda ({free_mb} MB VRAM free)")
    return "cuda"


class RAGService:
    """
    Focused RAG for follow-up Q&A on a specific paper.

    Context  = paper summary + abstract (not broad corpus retrieval).
    Model    = google/flan-t5-large (free, local, no API key).
    Strategy = tight prompt grounded in ONE paper to minimize hallucination.
    """

    def __init__(self):
        self._tokenizer = None
        self._model = None
        self._device: str = None   # resolved at first load, not at import

    # ── Model Loading ─────────────────────────────────────────────────────────

    def _get_model(self):
        """
        Lazy-load flan-t5-large with fp16 on GPU (or quantized CPU fallback).
        Called once — model stays loaded for the lifetime of the process.
        """
        if self._model is None:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

            logger.info(f"Loading RAG LLM: {settings.rag_llm_model}")

            # Resolve device at load time (after embedding model may have loaded)
            self._device = _resolve_rag_device()

            self._tokenizer = AutoTokenizer.from_pretrained(settings.rag_llm_model)

            if self._device == "cuda":
                # Phase 3 Change 11: fp16 + device_map="cuda"
                # torch_dtype=float16: halves VRAM (fp32 ~3GB → fp16 ~1.5GB)
                # device_map="cuda": places all layers on GPU
                self._model = AutoModelForSeq2SeqLM.from_pretrained(
                    settings.rag_llm_model,
                    torch_dtype=torch.float16,
                    device_map="cuda",
                )
                # Log VRAM after load
                allocated_mb = torch.cuda.memory_allocated() / 1e6
                reserved_mb = torch.cuda.memory_reserved() / 1e6
                logger.info(
                    f"flan-t5-large loaded on CUDA (fp16) | "
                    f"allocated={allocated_mb:.0f} MB | reserved={reserved_mb:.0f} MB"
                )

            else:
                # CPU fallback: load in fp32 then apply dynamic int8 quantization.
                # Dynamic quantization: Linear layers run in int8 during inference.
                # Speed: ~1.5–2× faster than fp32 CPU. Accuracy loss: negligible
                # for text generation tasks.
                self._model = AutoModelForSeq2SeqLM.from_pretrained(
                    settings.rag_llm_model
                )
                self._model = torch.quantization.quantize_dynamic(
                    self._model,
                    {torch.nn.Linear},
                    dtype=torch.qint8,
                )
                logger.info("flan-t5-large loaded on CPU with int8 quantization")

            logger.info(
                f"RAG LLM ready | model={settings.rag_llm_model} | device={self._device}"
            )

        return self._tokenizer, self._model

    # ── Inference ─────────────────────────────────────────────────────────────

    def _generate_sync(self, prompt: str) -> str:
        """
        Synchronous generation. Runs in an executor so it never blocks the
        FastAPI event loop.

        Phase 3 Change 11 modifications:
          - inputs moved to self._device so GPU model receives CUDA tensors
          - max_new_tokens: 256 → 512 (larger model, better long-form answers)
          - num_beams stays at 4 (beam search for quality over greedy)
        """
        tokenizer, model = self._get_model()

        # Tokenize and move tensors to the model\'s device
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            max_length=512,
            truncation=True,
        ).to(self._device)   # Phase 3 Change 11: .to(device) — required for CUDA model

        # flan-t5 generates better answers with num_beams=4:
        # beam search explores multiple continuations, selecting the highest
        # probability sequence. More beams = higher quality, more compute.
        # 4 beams is the established sweet spot for instruction-following models.
        with torch.no_grad():   # no gradient tracking needed for inference
            outputs = model.generate(
                **inputs,
                max_new_tokens=512,         # Phase 3 Change 11: 256 → 512
                num_beams=4,
                early_stopping=True,
                no_repeat_ngram_size=3,     # prevent repetitive loops
                length_penalty=1.5,         # favour longer, more complete answers
            )

        return tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

    # ── Prompt Engineering ────────────────────────────────────────────────────

    def _build_followup_prompt(
        self,
        question: str,
        summary: str,
        abstract: str,
        title: str,
    ) -> str:
        """
        Tight grounded prompt. Context = ONE paper only.

        Design decisions:
        - "ONLY the information from this paper" — hard grounding instruction
          prevents the model from drawing on its pre-training knowledge
        - Explicit fallback phrase — instructs the model to say "not covered"
          rather than hallucinating an answer from training data
        - abstract[:600] — the abstract is the highest-density factual text;
          truncating to 600 chars keeps it within the 512-token input budget
          alongside the summary and instructions
        - Both summary AND abstract included — summary gives structure,
          abstract gives precise original language
        """
        context = (
            f"Title: {title}\\n\\n"
            f"Summary: {summary}\\n\\n"
            f"Abstract: {abstract[:600]}"
        )
        return (
            f"You are a research assistant. Answer the question using ONLY "
            f"the information from this paper. If the answer is not in the paper, "
            f"say \\'This paper does not address that topic.\\'\\n\\n"
            f"Paper:\\n{context}\\n\\n"
            f"Question: {question}\\n\\n"
            f"Answer:"
        )

    # ── Public API ────────────────────────────────────────────────────────────

    async def answer_followup(
        self,
        arxiv_id: str,
        question: str,
        summary_context: str = None,
    ) -> dict:
        """
        Answer a follow-up question grounded in a specific paper.

        Args:
            arxiv_id:        arXiv paper ID (e.g., "2301.12345")
            question:        User\'s question about the paper
            summary_context: Optional pre-computed summary to use as context.
                             If None, uses the cached summary in MongoDB, or
                             falls back to the abstract.
        Returns:
            dict with keys: arxiv_id, question, answer, model_used, device_used
        """
        from app.database import get_database

        db = get_database()
        paper = await db.papers.find_one({"arxiv_id": arxiv_id})

        if not paper:
            return {
                "arxiv_id": arxiv_id,
                "question": question,
                "answer": "Paper not found in database.",
                "model_used": settings.rag_llm_model,
                "device_used": "n/a",
            }

        title = paper.get("title", "Unknown Paper")
        abstract = paper.get("abstract", "")

        # Priority: caller-provided context > DB-cached summary > abstract
        summary = summary_context or paper.get("summary") or abstract

        prompt = self._build_followup_prompt(question, summary, abstract, title)

        loop = asyncio.get_event_loop()
        answer = await loop.run_in_executor(
            None, lambda: self._generate_sync(prompt)
        )

        logger.info(
            f"RAG answer for {arxiv_id}: {len(answer.split())} words | "
            f"device={self._device or 'not_loaded_yet'}"
        )

        return {
            "arxiv_id": arxiv_id,
            "question": question,
            "answer": answer,
            "model_used": settings.rag_llm_model,
            "device_used": self._device or "auto",
        }


# Module-level singleton
rag_service = RAGService()