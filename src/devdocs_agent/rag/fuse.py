"""RRF(Reciprocal Rank Fusion): 순위만으로 여러 검색 결과를 합친다(설계서 2-3)."""

K = 60


def rrf(*rankings: list[str], k: int = K) -> list[tuple[str, float]]:
    """각 목록에서 r 번째(1부터)인 항목에 1/(k+r) 을 더한다. BM25 점수와 코사인 유사도는 단위가 달라 더할 수 없다."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for r, key in enumerate(ranking, 1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + r)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)