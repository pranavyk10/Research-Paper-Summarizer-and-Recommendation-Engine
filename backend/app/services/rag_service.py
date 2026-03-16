import asyncio
from loguru import logger
from app.config import settings


class RAGService:
    """
    Focused RAG for follow-up Q&A on a specific paper.
    Context = paper summary + abstract (not broad retrieval).
    Model = google/flan-t5-base (free, local, no API key).
    """

    def __init__(self):
        self._tokenizer = None
        self._model = None

    def _get_model(self):
        if self._model is None:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            logger.info(f"Loading RAG LLM: {settings.rag_llm_model}")
            self._tokenizer = AutoTokenizer.from_pretrained(settings.rag_llm_model)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(settings.rag_llm_model)
            logger.info("RAG LLM loaded")
        return self._tokenizer, self._model

    def _generate_sync(self, prompt: str) -> str:
        tokenizer, model = self._get_model()
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            max_length=512,
            truncation=True,
        )
        outputs = model.generate(
            **inputs,
            max_new_tokens=settings.rag_max_new_tokens,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=3,
            length_penalty=1.5,
        )
        return tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

    def _build_followup_prompt(
        self,
        question: str,
        summary: str,
        abstract: str,
        title: str,
    ) -> str:
        """
        Tight prompt grounded in ONE paper only.
        Reduces hallucination by limiting context to known text.
        """
        context = f"Title: {title}\n\nSummary: {summary}\n\nAbstract: {abstract[:600]}"
        return (
            f"You are a research assistant. Answer the question using ONLY "
            f"the information from this paper. If the answer is not in the paper, "
            f"say 'This paper does not address that topic.'\n\n"
            f"Paper:\n{context}\n\n"
            f"Question: {question}\n\n"
            f"Answer:"
        )

    async def answer_followup(
        self,
        arxiv_id: str,
        question: str,
        summary_context: str = None,
    ) -> dict:
        """
        Answer a follow-up question grounded in a specific paper.
        Uses the paper's summary + abstract as sole context.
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
            }

        title = paper.get("title", "Unknown Paper")
        abstract = paper.get("abstract", "")
        # Use passed summary, or cached DB summary, or abstract as fallback
        summary = (
            summary_context
            or paper.get("summary")
            or abstract
        )

        prompt = self._build_followup_prompt(question, summary, abstract, title)

        loop = asyncio.get_event_loop()
        answer = await loop.run_in_executor(
            None, lambda: self._generate_sync(prompt)
        )

        logger.info(f"Follow-up answer for {arxiv_id}: {len(answer.split())} words")

        return {
            "arxiv_id": arxiv_id,
            "question": question,
            "answer": answer,
            "model_used": settings.rag_llm_model,
        }


rag_service = RAGService()
