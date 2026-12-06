"""Small-model evidence shaping helpers."""


def next_actions(degraded: bool, results: list[dict]) -> list[str]:
    actions = []
    if degraded:
        actions.append("Retrieval or ranking reduced usable coverage. A retry may help.")
    if len(results) < 3:
        actions.append("Rephrase the query or relax filters if you need more sources.")
    return actions


def limit_passages(passages: list[tuple[str, float]], max_passages: int, max_chars: int) -> list[tuple[str, float]]:
    kept: list[tuple[str, float]] = []
    used = 0
    for text, score in passages:
        remaining = max_chars - used
        if remaining <= 0 or len(kept) >= max_passages:
            break
        clipped = text if len(text) <= remaining else text[: max(0, remaining - 1)].rstrip() + "…"
        if clipped:
            kept.append((clipped, score))
            used += len(clipped)
    return kept
