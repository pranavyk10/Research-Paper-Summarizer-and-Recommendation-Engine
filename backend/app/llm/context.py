from typing import List

from app.config import settings


def estimate_tokens(text: str) -> int:
    """Conservative token estimate for academic English (~3 chars/token)."""
    return max(1, len(text or "") // 3)


def chars_for_tokens(tokens: int) -> int:
    return tokens * 3


def get_shrink_budgets() -> list[int]:
    ratios = [
        float(x.strip())
        for x in settings.llm_context_shrink_ratios.split(",")
        if x.strip()
    ]
    if not ratios:
        ratios = [1.0, 0.65, 0.4, 0.25, 0.15]
    base = settings.llm_max_context_chars
    seen: set[int] = set()
    budgets: list[int] = []
    for ratio in ratios:
        budget = max(settings.llm_min_context_chars, int(base * ratio))
        if budget not in seen:
            seen.add(budget)
            budgets.append(budget)
    return budgets


def top_k_for_shrink_step(step_index: int, base_top_k: int) -> int:
    ladder = [
        base_top_k,
        max(3, base_top_k - 2),
        max(2, (base_top_k + 1) // 2),
        1,
        1,
    ]
    return ladder[min(step_index, len(ladder) - 1)]


def effective_char_budget(
    max_output_tokens: int,
    system: str = "",
    overhead_chars: int = 200,
) -> int:
    """Input char budget after reserving system prompt, output tokens, and overhead."""
    reserved = (
        chars_for_tokens(max_output_tokens)
        + len(system or "")
        + overhead_chars
    )
    return max(settings.llm_min_context_chars, settings.llm_max_context_chars - reserved)


def fit_user_to_token_budget(user: str, max_input_tokens: int) -> str:
    max_chars = chars_for_tokens(max_input_tokens)
    if len(user or "") <= max_chars:
        return user or ""
    return truncate_words(user, max(50, max_chars // 5))


def fit_prompt_to_budget(
    system: str,
    user: str,
    max_input_tokens: int,
    max_output_tokens: int = 0,
) -> tuple[str, str]:
    """Trim user content while preserving the system prompt."""
    system_tokens = estimate_tokens(system)
    output_reserve = max_output_tokens
    available = max(100, max_input_tokens - system_tokens - output_reserve)
    return system, fit_user_to_token_budget(user, available)


def truncate_words(text: str, max_words: int) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words])


def fit_chunks_to_budget(chunks: List[str], max_chars: int) -> List[str]:
    """Trim chunks so prompts stay under token limits."""
    if not chunks:
        return chunks

    per_chunk_words = max(120, min(350, max_chars // max(len(chunks), 1) // 5))
    trimmed = [truncate_words(c, per_chunk_words) for c in chunks]

    joined = "\n\n".join(trimmed)
    if len(joined) <= max_chars:
        return trimmed

    keep = max(1, len(trimmed) * max_chars // max(len(joined), 1))
    return trimmed[:keep]


def fit_chunk_dicts_to_budget(chunks: list[dict], max_chars: int) -> list[dict]:
    """Trim chunk dicts (with 'text' key) to fit a char budget."""
    texts = fit_chunks_to_budget([c.get("text", "") for c in chunks], max_chars)
    return [{**chunks[i], "text": texts[i]} for i in range(len(texts))]
