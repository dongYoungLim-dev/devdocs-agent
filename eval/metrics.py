"""검색 지표(설계서 4-2). ranked 는 대표 청크 키(canonical_key) 목록이다. 사본 적중은 대표 청크 적중으로 센다."""

import math


def first_hit_rank(ranked: list[str], gold: set[str]) -> int | None:
    return next((i for i, key in enumerate(ranked, 1) if key in gold), None)


def recall_at(ranked: list[str], gold: set[str], k: int) -> float:
    """gold 중 하나라도 상위 k 안에 있으면 1(설계서 4-2 정의)."""
    r = first_hit_rank(ranked[:k], gold)
    return 1.0 if r else 0.0


def mrr(ranked: list[str], gold: set[str], k: int = 10) -> float:
    r = first_hit_rank(ranked[:k], gold)
    return 1.0 / r if r else 0.0


def ndcg_at(ranked: list[str], gold: set[str], k: int = 10) -> float:
    """정답이면 1, 아니면 0 인 이진 관련도. 같은 대표 청크가 사본으로 여러 번 나오면 처음 한 번만 센다."""
    seen, dcg = set(), 0.0
    for i, key in enumerate(ranked[:k], 1):
        if key in gold and key not in seen:
            dcg += 1.0 / math.log2(i + 1)
            seen.add(key)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(gold), k) + 1))
    return dcg / ideal if ideal else 0.0


def set_scores(found: set[str], gold: set[str]) -> tuple[float, float]:
    """집합 정밀도와 재현율(find_table 과 SQL 묶음 비교에 쓴다)."""
    hit = len(found & gold)
    return (hit / len(found) if found else (1.0 if not gold else 0.0)), (hit / len(gold) if gold else 1.0)


def percentile(values: list[float], p: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, max(0, math.ceil(p / 100 * len(s)) - 1))] if s else 0.0