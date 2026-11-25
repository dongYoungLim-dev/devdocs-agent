"""질문 하나를 프롬프트 근거로 바꾼다: 검색 → 외부 전송 거르기 → 토큰 예산. /v1/chat 과 eval/run_answer.py 가 같이 쓴다."""

from devdocs_agent.agent import budget
from devdocs_agent.llm.profiles import Target

SEARCH_MODE = "s2"  # M2 검색 비교에서 가장 좋고 빨랐다(Recall@5 0.41, p50 79ms). 03_측정/2026-11-23-M2-검색비교
K = 10


async def retrieve(searcher, question: str, target: Target) -> tuple[list, int]:
    """(근거 청크, 외부 전송이 막혀 뺀 청크 수). 외부 프로필(allow_egress=true)이면 egress=false 청크를 뺀다(설계서 v0.3)."""
    hits = await searcher.search(question, SEARCH_MODE, K)
    allowed = [h for h in hits if h.egress or not target.allow_egress]
    return budget.fit(allowed), len(hits) - len(allowed)