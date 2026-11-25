"""토큰 예산(설계서 2-7). 검색 청크는 6,000 토큰 안에서 순위가 높은 것부터 채운다."""

CHUNK_BUDGET = 6000


def fit(hits: list, limit: int = CHUNK_BUDGET) -> list:
    """순위대로 넣다가 다음 청크가 넘치면 멈춘다. 첫 청크는 넘쳐도 넣는다(근거가 하나도 없으면 답할 수 없다)."""
    out, used = [], 0
    for h in hits:
        if out and used + h.est_tokens > limit:
            break
        out.append(h)
        used += h.est_tokens
    return out