"""RAG 답변 부품: 토큰 예산, 인용 번호, 거절 판별, 채점 출력 해석 (설계서 8장 단위 테스트)."""

import sys
from pathlib import Path

from devdocs_agent.agent import budget, prompts
from devdocs_agent.rag.search import Hit

# eval/ 은 패키지가 아니라 경로를 더한 뒤 가져온다(run_retrieval.py 와 같은 방식)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
from judge import parse


def hit(key: str, tokens: int) -> Hit:
    return Hit(key, key, f"[{key}]", 0.0, True, "본문", tokens)


def test_budget_keeps_rank_order_and_stops_at_limit():
    hits = [hit("a", 3000), hit("b", 2500), hit("c", 1000), hit("d", 100)]
    assert [h.chunk_key for h in budget.fit(hits, 6000)] == ["a", "b"]  # c 가 넘치면 거기서 멈춘다(d 로 건너뛰지 않는다)


def test_budget_keeps_first_chunk_even_if_too_big():
    assert [h.chunk_key for h in budget.fit([hit("a", 9000), hit("b", 10)], 6000)] == ["a"]


def test_cited_numbers():
    assert prompts.cited_numbers("A 다 [2]. B 다 [1, 3]. 다시 A [2].") == [2, 1, 3]
    assert prompts.cited_numbers("인용 없음") == []


def test_refusal():
    assert prompts.is_refusal(prompts.REFUSAL)
    assert not prompts.is_refusal("근거 [1] 에 따르면 md 다.")


def test_judge_parse():
    assert parse('생각 끝. {"facts": [true, false], "wrong": false}', 2) == {"facts": [True, False], "wrong": False}
    assert parse('{"facts": [true], "wrong": false}', 2) is None  # 사실 개수가 다르면 채점 실패
    assert parse("JSON 없음", 1) is None